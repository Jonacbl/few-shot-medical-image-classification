"""Few-shot heads and deterministic tool routing for one medical image."""

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import f1_score
from sklearn.svm import LinearSVC


def linear_head(train, labels):
    return LogisticRegression(C=10.0, max_iter=400).fit(train, labels)


def prototype_scores(train, labels, query):
    prototypes = np.stack([train[labels == c].mean(axis=0) for c in np.unique(labels)])
    prototypes /= np.maximum(np.linalg.norm(prototypes, axis=1, keepdims=True), 1e-12)
    return query @ prototypes.T


def candidate_pairs(scores):
    return np.argsort(-scores, axis=1, kind='stable')[:, :2]


def gaps(scores, pairs):
    best = np.take_along_axis(scores, pairs, axis=1)
    return best[:, 0] - best[:, 1]


def compare_neighbors(similarities, labels, pairs, paired, neighbors=2):
    """A positive difference means the runner-up has stronger evidence."""
    count = len(similarities)
    if paired:
        evidence = []
        for side in range(2):
            eligible = labels[None, :] == pairs[:, side, None]
            similarities_for_class = np.where(eligible, similarities, -np.inf)
            indices = np.argsort(-similarities_for_class, axis=1, kind='stable')[:, :neighbors]
            top = np.take_along_axis(similarities_for_class, indices, axis=1)
            evidence.append(top.mean(axis=1))
        return evidence[1] - evidence[0], np.column_stack((evidence[0], evidence[1]))

    indices = np.argsort(-similarities, axis=1, kind='stable')[:, :2 * neighbors]
    top = np.take_along_axis(similarities, indices, axis=1)
    weights = np.exp(5.0 * (top - 1.0))
    totals = weights.sum(axis=1)
    evidence = np.zeros((count, 2))
    for side in range(2):
        evidence[:, side] = (weights * (labels[indices] == pairs[:, side, None])).sum(axis=1) / totals
    return evidence[:, 1] - evidence[:, 0], evidence


@dataclass
class Calibration:
    gate: float
    global_margin: float
    paired_margin: float
    loo_calls: int


def calibrate(train, labels, route_fraction):
    scores = np.empty((len(labels), len(np.unique(labels))))
    for i in range(len(labels)):
        keep = np.arange(len(labels)) != i
        scores[i] = linear_head(train[keep], labels[keep]).decision_function(train[i:i + 1])[0]
    pairs = candidate_pairs(scores)
    gap = gaps(scores, pairs)
    gate = float(np.quantile(gap, route_fraction))
    active = gap <= gate
    row = np.flatnonzero(active)
    similarities = train[row] @ train.T
    similarities[np.arange(len(row)), row] = -np.inf  # Never retrieve the held-out image.
    thresholds = []
    for paired, candidates in ((False, (0.0, 0.25, 0.50, 0.75, np.inf)),
                               (True, (0.0, 0.02, 0.04, 0.08, np.inf))):
        difference, _ = compare_neighbors(similarities, labels, pairs[active], paired)
        best = (-np.inf, -np.inf)
        best_threshold = np.inf
        for threshold in candidates:
            flips = row[difference > threshold]
            predicted = pairs[:, 0].copy()
            predicted[flips] = pairs[flips, 1]
            objective = (f1_score(labels, predicted, average='macro'), -len(flips))
            if objective > best:
                best, best_threshold = objective, threshold
        thresholds.append(best_threshold)
    return Calibration(gate, *thresholds, len(row))


def route(scores, features, support, labels, active, threshold, paired):
    pairs = candidate_pairs(scores)
    selected = np.flatnonzero(active)
    difference, evidence = compare_neighbors(features[selected] @ support.T, labels,
                                              pairs[selected], paired)
    flips = selected[difference > threshold]
    updated = scores.copy()
    updated[flips, pairs[flips, 0]] = scores[flips, pairs[flips, 1]]
    updated[flips, pairs[flips, 1]] = scores[flips, pairs[flips, 0]]
    prediction = pairs[:, 0].copy()
    prediction[flips] = pairs[flips, 1]
    return updated, prediction, flips, evidence


def baseline_scores(train, labels, query, text, visual_method):
    similarity = query @ train.T
    onehot = np.eye(len(np.unique(labels)))[labels]
    nearest = np.argsort(-similarity, axis=1, kind='stable')[:, :5]
    # Similarity is a small, deterministic tie-breaker for equal vote counts.
    k_neighbor = onehot[nearest].sum(axis=1) + 1e-3 * (
        onehot[nearest] * np.take_along_axis(similarity, nearest, axis=1)[..., None]
    ).sum(axis=1)
    scores = {
        visual_method: linear_head(train, labels).decision_function(query),
        'Nearest prototype': prototype_scores(train, labels, query),
        'Cosine 5-NN': k_neighbor,
        'Ridge classifier': RidgeClassifier(alpha=0.1).fit(train, labels).decision_function(query),
        'Linear SVM': LinearSVC(C=1.0, dual=False).fit(train, labels).decision_function(query),
    }
    if len(text):
        zero = 100.0 * (query @ text.T)
        cache = np.exp(5.0 * (similarity - 1.0)) @ onehot
        scores['BiomedCLIP zero-shot'] = zero
        scores['Tip-Adapter (fixed)'] = zero + 20.0 * cache
    return scores


def trained_cache_scores(train, labels, query, text):
    """Tip-Adapter-F with fixed settings and a single cached view per support image."""
    import torch
    from torch.nn.functional import cross_entropy, one_hot

    train = torch.as_tensor(train)
    query = torch.as_tensor(query)
    text = torch.as_tensor(text)
    targets = torch.as_tensor(labels, dtype=torch.long)
    values = one_hot(targets, len(text)).to(dtype=train.dtype)
    keys = torch.nn.Parameter(train.clone())
    optimizer = torch.optim.AdamW([keys], lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    train_text = 100.0 * (train @ text.T)
    for _ in range(30):
        optimizer.zero_grad()
        cache = torch.exp(5.0 * (train @ keys.T - 1.0)) @ values
        cross_entropy(train_text + 20.0 * cache, targets).backward()
        optimizer.step()
        scheduler.step()
    with torch.no_grad():
        cache = torch.exp(5.0 * (query @ keys.T - 1.0)) @ values
        return (100.0 * (query @ text.T) + 20.0 * cache).numpy()


def lp_plus_plus_scores(train, labels, query, text):
    """LP++ block updates with a fixed 300-epoch budget and no validation labels."""
    train = train.astype(np.float64)
    text = text.astype(np.float64)
    targets = np.eye(len(text))[labels]
    similarity = train @ text.T
    counts = targets.sum(axis=0)
    weight = targets.T @ train
    alpha = np.full(len(text), 250.0 * ((targets * similarity).sum(axis=0) / counts).mean())
    bias = np.zeros(len(text))
    weight_velocity = np.zeros_like(weight)
    bias_velocity = np.zeros_like(bias)
    lr_weight = 4 * len(train) / np.linalg.eigvalsh(train @ train.T)[-1]
    lr_alpha = len(train) / (4 * np.square(similarity).sum(axis=0).max())
    for step in range(300):
        logits = train @ weight.T + bias + alpha * similarity
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        gradient = (probabilities - targets) / len(train)
        weight_velocity = 0.9 * weight_velocity + gradient.T @ train
        bias_velocity = 0.9 * bias_velocity + gradient.sum(axis=0)
        weight -= lr_weight * weight_velocity
        bias -= lr_weight * bias_velocity
        if (step + 1) % 10 == 0:
            alpha -= lr_alpha * (gradient * similarity).sum(axis=0)
    return query @ weight.T + bias + alpha * (query @ text.T)
