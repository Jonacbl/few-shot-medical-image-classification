"""BiomedCLIP prompt adaptations for the same-budget baseline suite."""

import torch
from torch import nn
from torch.nn import functional as F

from .biodpp_model import BioDPP, CONTEXT, CONTEXT_LENGTH, token_batch


class BiomedCoOp(BioDPP):
    """BiomedCoOp teacher consistency and distillation losses."""

    def __init__(self, backbone, tokenizer, data_name, classes, teachers):
        super().__init__(backbone, tokenizer, classes, teachers)
        self.semantic_weight, self.distill_weight = (5.0, 20.0) if data_name == 'derma' else (0.25, 0.25)

    def forward(self, images):
        return self.scale * (images @ self.text_features().T)

    def training_loss(self, images, labels):
        text = self.text_features()
        scores = self.scale * (images @ text.T)
        ce = F.cross_entropy(scores, labels)
        semantic = F.mse_loss(text, self.teacher_mean)
        distill = F.kl_div(F.log_softmax(scores, dim=1),
                           F.log_softmax(self.teacher_logits(images), dim=1),
                           reduction='sum', log_target=True) / scores.numel()
        return ce + self.semantic_weight * semantic + self.distill_weight * distill


class ConditionalPrompt(nn.Module):
    """CoCoOp's image-conditioned context, with batched text encoding."""

    def __init__(self, backbone, tokenizer, classes, conditional=True):
        super().__init__()
        self.backbone = backbone
        text = backbone.text
        device = backbone.logit_scale.device
        pad = text.config.pad_token_id
        tokens = token_batch(tokenizer, [f'{CONTEXT} {label}.' for label in classes], pad).to(device)
        with torch.no_grad():
            base = text.transformer.get_input_embeddings()(tokens)
        self.context = nn.Parameter(base[0, 1:1 + CONTEXT_LENGTH].clone())
        self.register_buffer('prefix', base[:, :1])
        self.register_buffer('suffix', base[:, 1 + CONTEXT_LENGTH:])
        self.register_buffer('mask', tokens.ne(pad).long())
        self.register_buffer('scale', backbone.logit_scale.detach().exp())
        self.meta_net = (nn.Sequential(nn.Linear(512, 32), nn.ReLU(), nn.Linear(32, 768))
                         if conditional else None)

    def encode(self, context):
        text = self.backbone.text
        n, classes = len(context), len(self.prefix)
        word_vectors = torch.cat((self.prefix.expand(n, -1, -1, -1),
                                  context[:, None].expand(-1, classes, -1, -1),
                                  self.suffix.expand(n, -1, -1, -1)), dim=2).flatten(0, 1)
        mask = self.mask.repeat(n, 1)
        output = text.transformer(inputs_embeds=word_vectors, attention_mask=mask)
        features = text.proj(text.pooler(output, mask)).float()
        return F.normalize(features, dim=-1).reshape(n, classes, -1)

    def forward(self, images):
        if self.meta_net is None:
            return self.scale * (images @ self.encode(self.context[None])[0].T)
        context = self.context[None] + self.meta_net(images)[:, None]
        return self.scale * torch.einsum('bd,bcd->bc', images, self.encode(context))
