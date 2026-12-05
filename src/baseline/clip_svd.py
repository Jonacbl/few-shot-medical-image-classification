"""Full-rank singular-value adaptation for BiomedCLIP (Health-X Lab, MIT)."""

import torch
from torch import nn
from torch.nn import functional as F

from ..medical_data import BIOMED_REVISION, CACHE


class SingularLinear(nn.Module):
    def __init__(self, factors, bias, device):
        super().__init__()
        u, s, vh = (item.to(device) for item in factors)
        self.register_buffer('u', u)
        self.register_buffer('vh', vh)
        self.register_buffer('initial', s)
        self.register_buffer('bias', bias)
        self.singular_values = nn.Parameter(s.clone())
        self.folded_weight = None

    def forward(self, x):
        if self.folded_weight is not None:
            return F.linear(x, self.folded_weight, self.bias)
        reduced = F.linear(x, self.vh)
        return F.linear(reduced * self.singular_values, self.u, self.bias)

    @torch.no_grad()
    def reset(self):
        self.folded_weight = None
        self.singular_values.copy_(self.initial)

    @torch.no_grad()
    def fold(self):
        self.folded_weight = (self.u * self.singular_values) @ self.vh


class SplitQKV(nn.Module):
    def __init__(self, projections):
        super().__init__()
        self.projections = nn.ModuleList(projections)

    def forward(self, x):
        return torch.cat([module(x) for module in self.projections], dim=-1)


def targets(backbone):
    visual = backbone.visual.trunk.blocks
    text = backbone.text.transformer.encoder.layer
    for idx, block in enumerate(visual):
        for parent, name, split in ((block.attn, 'qkv', True), (block.attn, 'proj', False),
                                    (block.mlp, 'fc1', False), (block.mlp, 'fc2', False)):
            part = 'attn' if parent is block.attn else 'mlp'
            yield f'visual.{idx}.{part}.{name}', parent, name, split
    for idx, block in enumerate(text):
        for part, parent, names in (('self', block.attention.self, ('query', 'key', 'value')),
                                    ('attention_output', block.attention.output, ('dense',)),
                                    ('intermediate', block.intermediate, ('dense',)),
                                    ('output', block.output, ('dense',))):
            for name in names:
                yield f'text.{idx}.{part}.{name}', parent, name, False


def factor_bank(backbone):
    path = CACHE / 'features' / f'clip-svd-factors-{BIOMED_REVISION}.pt'
    if path.exists():
        return torch.load(path, map_location='cpu', weights_only=True)
    bank = {}
    layers = list(targets(backbone))
    old_threads = torch.get_num_threads()
    torch.set_num_threads(6)
    try:
        for idx, (key, parent, name, split) in enumerate(layers, 1):
            weight = getattr(parent, name).weight.detach().float().cpu()
            bank[key] = [tuple(torch.linalg.svd(chunk, full_matrices=False))
                         for chunk in (weight.chunk(3) if split else (weight,))]
            if idx % 20 == 0 or idx == len(layers):
                print(f'  CLIP-SVD factors: {idx}/{len(layers)} projections', flush=True)
    finally:
        torch.set_num_threads(old_threads)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.partial')
    torch.save(bank, temporary)
    temporary.replace(path)
    return bank


def install(backbone):
    bank = factor_bank(backbone)
    installed = []
    for key, parent, name, split in list(targets(backbone)):
        original = getattr(parent, name)
        biases = original.bias.detach().chunk(3) if split else (original.bias.detach(),)
        projections = [SingularLinear(factors, bias, original.weight.device)
                       for factors, bias in zip(bank[key], biases)]
        setattr(parent, name, SplitQKV(projections) if split else projections[0])
        installed.extend(projections)
    return installed
