"""BioDPP prompt learner adapted from Miaopingyi/BioDPP (MIT, see LICENSE-BioDPP)."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


CONTEXT = 'a photo of a'
CONTEXT_LENGTH = 4


def token_batch(tokenizer, phrases, pad):
    tokens = tokenizer(phrases)
    # BiomedBERT uses right padding. Masked suffix positions do not affect CLS pooling.
    return tokens[:, :int(tokens.ne(pad).sum(dim=1).max())].contiguous()


def teacher_embeddings(model, tokenizer, data, device, overrides=None):
    asset = Path(__file__).with_name(f'{data.name}_teachers.json')
    bank = json.loads(asset.read_text(encoding='utf-8'))
    bank.update(overrides or {})
    descriptions = [bank[label] for label in data.classes]
    if any(len(items) != 50 for items in descriptions):
        raise ValueError(f'Expected 50 teacher prompts per class in {asset}')
    pad = model.text.config.pad_token_id
    tokens = token_batch(tokenizer, [item for items in descriptions for item in items], pad)
    with torch.no_grad():
        features = torch.cat([model.encode_text(batch.to(device)) for batch in tokens.split(32)])
    return F.normalize(features.float(), dim=-1).reshape(len(data.classes), 50, -1)


class BioDPP(nn.Module):
    def __init__(self, model, tokenizer, classes, teachers):
        super().__init__()
        self.backbone = model.requires_grad_(False).eval()
        device = model.logit_scale.device
        text = model.text
        pad = text.config.pad_token_id
        tokens = token_batch(tokenizer, [f'{CONTEXT} {name}.' for name in classes], pad).to(device)
        context_tokens = token_batch(tokenizer, [CONTEXT], pad).to(device)
        if context_tokens.shape[1] != CONTEXT_LENGTH + 2:
            raise ValueError('The upstream context initializer must tokenize to four tokens')
        embedding = text.transformer.get_input_embeddings()
        with torch.no_grad():
            word_vectors = embedding(tokens)
            initial = embedding(context_tokens)[0, 1:1 + CONTEXT_LENGTH].clone()
        self.context = nn.Parameter(initial)
        self.register_buffer('prefix', word_vectors[:, :1])
        self.register_buffer('suffix', word_vectors[:, 1 + CONTEXT_LENGTH:])
        self.register_buffer('attention_mask', tokens.ne(pad).long())
        self.register_buffer('teachers', teachers)
        self.register_buffer('teacher_mean', F.normalize(teachers.mean(dim=1), dim=-1))
        self.register_buffer('scale', model.logit_scale.detach().float().exp())
        self.reward_baseline = None

    def text_features(self):
        text = self.backbone.text
        context = self.context.unsqueeze(0).expand(len(self.prefix), -1, -1)
        word_vectors = torch.cat((self.prefix, context, self.suffix), dim=1)
        output = text.transformer(inputs_embeds=word_vectors, attention_mask=self.attention_mask)
        return F.normalize(text.proj(text.pooler(output, self.attention_mask)).float(), dim=-1)

    @torch.no_grad()
    def teacher_logits(self, images):
        # Each prompt index supplies one description for every class.
        similarities = torch.einsum('bd,cpd->bpc', images, self.teachers)
        scores = similarities.amax(dim=-1).mean(dim=0) * self.scale
        median = scores.median()
        deviation = (scores - median).abs().median()
        z = (scores - median) / deviation.clamp_min(torch.finfo(scores.dtype).eps)
        selected = ((z - z.mean()).abs() <= 1.5 * z.std()).to(self.teachers.dtype)
        centroids = F.normalize(torch.einsum('cpd,p->cd', self.teachers, selected), dim=-1)
        return self.scale * (images @ centroids.T)

    def losses(self, images, labels):
        text = self.text_features()
        logits = self.scale * (images @ text.T)
        log_probs = F.log_softmax(logits, dim=-1)
        correct_log_probs = log_probs.gather(1, labels[:, None]).squeeze(1)
        ce = -correct_log_probs.mean()
        semantic = F.mse_loss(text, self.teacher_mean)
        distill = F.kl_div(log_probs, F.log_softmax(self.teacher_logits(images), dim=-1),
                           reduction='batchmean', log_target=True)
        with torch.no_grad():
            correct = logits.argmax(dim=1).eq(labels).float()
            rewards = 0.6 * correct + 0.4 * correct_log_probs
            mean_reward = rewards.mean()
            self.reward_baseline = (mean_reward if self.reward_baseline is None
                                    else 0.9 * self.reward_baseline + 0.1 * mean_reward)
            advantage = rewards - self.reward_baseline
        policy = -(correct_log_probs * advantage).mean()
        total = ce + 0.75 * semantic + 0.75 * distill + 0.25 * policy
        return torch.stack((total, ce, semantic, distill, policy))
