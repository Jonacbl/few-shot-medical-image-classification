"""Training and evaluation shared by the end-to-end image baselines."""

import math

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from .biodpp_model import token_batch
from .evi_steer import EviSteer


def svd_logits(backbone, images, tokens):
    visual = F.normalize(backbone.encode_image(images).float(), dim=-1)
    text = F.normalize(backbone.encode_text(tokens).float(), dim=-1)
    return backbone.logit_scale.exp() * (visual @ text.T)


def fit_images(model, name, images, labels, tokens, transform, config, device):
    epochs = config['epochs']
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=config['lr'], weight_decay=0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=400 if name == 'evi_steer' else epochs, eta_min=1e-6)
    use_cuda = device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=use_cuda)
    model.train()
    history = []
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        for batch in torch.randperm(len(images)).split(config['batch_size']):
            optimizer.zero_grad(set_to_none=True)
            for rows in batch.split(config['microbatch']):
                pixels = torch.stack([transform(images[i]) for i in rows]).to(device)
                target = labels[rows.to(device)]
                with torch.autocast(device_type=device.type, enabled=use_cuda):
                    if name == 'evi_steer':
                        logits, penalty = model(pixels, tokens)
                        loss = F.cross_entropy(logits, target) + 1e-4 * penalty
                    else:
                        loss = F.cross_entropy(svd_logits(model, pixels, tokens), target)
                scaler.scale(loss * (len(rows) / len(batch))).backward()
                total += loss.detach() * len(rows)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
        mean = float(total / len(images))
        if not math.isfinite(mean):
            raise RuntimeError(f'Nonfinite {name} loss at epoch {epoch + 1}')
        if epoch == 0 or (epoch + 1) % 25 == 0:
            print(f'  epoch {epoch + 1}/{epochs}, loss {mean:.4f}', flush=True)
        history.append({'epoch': epoch + 1, 'loss': mean, 'lr': scheduler.get_last_lr()[0]})
    return history


@torch.inference_mode()
def score_images(name, model, backbone, images, preprocess, tokens, device):
    model.eval()
    chunks = []
    scale = backbone.logit_scale.exp()
    with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
        if name == 'evi_steer':
            text, alphas = model.text_branch(tokens)
        else:
            text = F.normalize(backbone.encode_text(tokens).float(), dim=-1)
        for start in range(0, len(images), 32):
            pixels = torch.stack([preprocess(Image.fromarray(img).convert('RGB'))
                                  for img in images[start:start + 32]]).to(device)
            if name == 'evi_steer':
                vision, _ = model.vision_branch(pixels, alphas, regularize=False)
            else:
                vision = F.normalize(backbone.encode_image(pixels).float(), dim=-1)
            chunks.append((scale * (vision @ text.T)).float().cpu().numpy())
    return np.concatenate(chunks)


def image_episode(name, data, backbone, tokenizer, support, config, device, preprocess, transform, svd_layers):
    if name == 'evi_steer':
        model = EviSteer(backbone).to(device)
    else:
        for layer in svd_layers:
            layer.reset()
        model = backbone
    phrases = [f'a photo of a {label}.' for label in data.classes]
    tokens = token_batch(tokenizer, phrases, backbone.text.config.pad_token_id).to(device)
    images = [Image.fromarray(data.images('train')[index]).convert('RGB') for index in support]
    labels = torch.as_tensor(data.train_y[support], device=device)
    history = fit_images(model, name, images, labels, tokens, transform, config, device)
    for layer in svd_layers:
        layer.fold()
    scores = score_images(name, model, backbone, data.images('test'), preprocess, tokens, device)
    state = {key: p.detach().cpu() for key, p in model.named_parameters() if p.requires_grad}
    for layer in svd_layers:
        layer.folded_weight = None
    return scores, history, state
