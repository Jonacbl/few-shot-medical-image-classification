"""Evi-Steer applied to the local OpenCLIP BiomedCLIP backbone (Health-X Lab, MIT)."""

import torch
from torch import nn
from torch.nn import functional as F


def gamma_kl(alpha):
    alpha = alpha.float().clamp_min(1e-6)
    return ((alpha - 1) * torch.digamma(alpha) - torch.lgamma(alpha)).mean()


class EvidentialAdapter(nn.Module):
    def __init__(self, channels, rank):
        super().__init__()
        self.down = nn.Linear(channels, 2 * rank, bias=False)
        self.up = nn.Linear(rank, channels, bias=False)
        nn.init.zeros_(self.up.weight)
        self.gate = nn.Linear(rank, 1, bias=False)
        self.strength = nn.Parameter(torch.zeros(1))

    def forward(self, activations, text_alpha=None):
        location, evidence = self.down(activations).chunk(2, dim=-1)
        alpha = F.softplus(evidence.float().square()) + 1.000001
        uncertainty = alpha.reciprocal()
        confidence = 1 - uncertainty
        if text_alpha is not None:
            text_uncertainty = text_alpha.reciprocal().mean(dim=0)
            text_confidence = 1 - text_uncertainty
            conflict = text_confidence * uncertainty + text_uncertainty * confidence
            confidence = text_confidence * confidence / (1 - conflict + 1e-6)
        delta = self.up(location) * self.gate(confidence).sigmoid() * self.strength.sigmoid()
        return delta, alpha


class EviSteer(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        vision_dim = backbone.visual.trunk.embed_dim
        text_dim = backbone.text.config.hidden_size
        depth = len(backbone.visual.trunk.blocks)
        self.visual_adapters = nn.ModuleList(EvidentialAdapter(vision_dim, 4) for _ in range(depth - 1))
        self.text_adapters = nn.ModuleList(EvidentialAdapter(text_dim, 4) for _ in range(depth - 1))

    def text_branch(self, tokens):
        text = self.backbone.text
        valid = tokens.ne(text.config.pad_token_id)
        activations = text.transformer.embeddings(input_ids=tokens)
        mask = (~valid[:, None, None, :]).to(activations.dtype) * torch.finfo(activations.dtype).min
        layers = text.transformer.encoder.layer
        activations = layers[0](activations, attention_mask=mask)[0]
        alphas = []
        for layer, adapter in zip(layers[1:], self.text_adapters):
            delta, alpha = adapter(activations)
            alphas.append(alpha[:, 0])
            activations = layer(activations + delta, attention_mask=mask)[0]
        return F.normalize(text.proj(activations[:, 0]).float(), dim=-1), alphas

    def vision_branch(self, images, text_alphas, regularize):
        vision = self.backbone.visual
        trunk = vision.trunk
        activations = trunk.norm_pre(trunk._pos_embed(trunk.patch_embed(images)))
        activations = trunk.blocks[0](activations)
        penalties = []
        for block, adapter, text_alpha in zip(trunk.blocks[1:], self.visual_adapters, text_alphas):
            delta, alpha = adapter(activations, text_alpha)
            activations = block(activations + delta)
            if regularize:
                penalties.append(gamma_kl(alpha))
        image_features = F.normalize(vision.head(trunk.norm(activations[:, 0])).float(), dim=-1)
        return image_features, torch.stack(penalties).mean() if penalties else None

    def forward(self, images, tokens):
        text, alphas = self.text_branch(tokens)
        vision, penalty = self.vision_branch(images, alphas, regularize=True)
        logits = self.backbone.logit_scale.exp() * (vision @ text.T)
        penalty = penalty + torch.stack([gamma_kl(alpha) for alpha in alphas]).mean()
        return logits, penalty
