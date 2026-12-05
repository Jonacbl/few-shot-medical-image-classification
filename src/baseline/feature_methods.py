"""Few-shot adapters for frozen BiomedCLIP embeddings."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics import accuracy_score
import torch
from torch import nn


def proker(train, labels, query, text):
    """Training-free ProKeR, selecting kernel parameters within the support set."""
    train, query, text = (value.astype(np.float64) for value in (train, query, text))
    targets = np.eye(len(text))[labels]
    residual = targets - train @ text.T
    identity = np.eye(len(train))
    distances = np.maximum(1 - train @ train.T, 0)
    best_score = -1
    for beta in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0):
        kernel = np.exp(-beta * distances)
        for regularization in (0.01, 0.03, 0.05, 0.10, 0.30, 1.0):
            factor = cho_factor(kernel + regularization * identity)
            coefficients = cho_solve(factor, residual)
            inverse_diagonal = cho_solve(factor, identity).diagonal()
            loo = targets - coefficients / inverse_diagonal[:, None]
            score = accuracy_score(labels, loo.argmax(axis=1))
            if score > best_score:
                best_score = score
                best_beta, best_regularization, best_coefficients = beta, regularization, coefficients
    affinity = np.exp(-best_beta * np.maximum(1 - query @ train.T, 0))
    scores = query @ text.T + affinity @ best_coefficients
    return scores, {'beta': best_beta, 'lambda': best_regularization, 'support_loo_accuracy': best_score}


def gda_discriminants(train, labels, classes):
    means = np.stack([train[labels == index].mean(axis=0) for index in range(classes)])
    centered = train - means[labels]
    # Woodbury identity for the shrinkage precision used by the published GDA baseline.
    ridge = max(np.square(centered).sum() / (len(train) - 1), 1e-12)
    gram = centered @ centered.T + ridge * np.eye(len(train))
    projected = cho_solve(cho_factor(gram), centered @ means.T)
    weights = (train.shape[1] / ridge) * (means.T - centered.T @ projected)
    bias = -0.5 * np.einsum('cd,dc->c', means, weights)
    return weights, bias


def gda(train, labels, query, text):
    """Training-free GDA with the support-only leave-one-out mixture selection."""
    train, query, text = (value.astype(np.float64) for value in (train, query, text))
    if np.bincount(labels, minlength=len(text)).min() < 2:
        raise ValueError('GDA leave-one-out selection needs at least two examples per class')
    zero = 100 * (train @ text.T)
    loo = np.empty_like(zero)
    index = np.arange(len(train))
    for i in index:
        kept = index != i
        weights, bias = gda_discriminants(train[kept], labels[kept], len(text))
        loo[i] = train[i] @ weights + bias
    grid = (0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
    alpha = max(grid, key=lambda a: accuracy_score(labels, (zero + a * loo).argmax(axis=1)))
    weights, bias = gda_discriminants(train, labels, len(text))
    scores = 100 * (query @ text.T) + alpha * (query @ weights + bias)
    return scores, {'alpha': alpha, 'support_loo_accuracy': accuracy_score(labels, (zero + alpha * loo).argmax(axis=1))}


class ClipAdapter(nn.Module):
    """Visual CLIP-Adapter with the BiomedCoOp repository's fixed mixture weight."""

    def __init__(self, text, scale):
        super().__init__()
        dim = text.shape[1]
        self.adapter = nn.Sequential(nn.Linear(dim, dim // 4, bias=False), nn.ReLU(),
                                     nn.Linear(dim // 4, dim, bias=False), nn.ReLU())
        self.register_buffer('text', text)
        self.register_buffer('scale', scale)

    def forward(self, images):
        return self.scale * (0.5 * images + 0.5 * self.adapter(images)) @ self.text.T
