"""Predict the dataset class for a single image with an exported Agent snapshot."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from torch.nn.functional import normalize

from .agent import candidate_pairs, gaps, route
from .medical_data import load_encoder


def image_feature(image, model, preprocess, device, backbone, size):
    image = image.convert('RGB')
    if size == 28 and image.size != (28, 28):
        image = image.resize((28, 28), Image.Resampling.LANCZOS)
    batch = preprocess(image).unsqueeze(0).to(device)
    with torch.inference_mode(), torch.autocast(device_type='cuda', enabled=device.type == 'cuda'):
        feature = model.encode_image(batch) if backbone == 'biomed' else model(batch)
        return normalize(feature.float(), dim=-1).cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--trace', action='store_true')
    args = parser.parse_args()

    with np.load(args.model, allow_pickle=False) as file:
        snapshot = dict(file)
    classes = snapshot['classes']
    device = torch.device(args.device)
    backbone = str(snapshot.get('backbone', 'biomed'))
    model, preprocess, _ = load_encoder(backbone, device)
    torch.set_num_threads(2)
    begin = perf_counter()
    with Image.open(args.image) as image:
        features = image_feature(image, model, preprocess, device, backbone, int(snapshot['size']))
        scores = features @ snapshot['coefficients'].T + snapshot['intercept']
        pairs = candidate_pairs(scores)
        gap = gaps(scores, pairs)
        active = gap <= float(snapshot['gate'])
        _, pred, _, evidence = route(scores, features, snapshot['support'], snapshot['support_labels'],
                                      active, float(snapshot['margin']), paired=True)
        elapsed_ms = 1000 * (perf_counter() - begin)
    answer = {'label_id': int(pred[0]), 'label': str(classes[pred[0]])}
    if args.trace:
        candidates = pairs[0]
        answer['trace'] = dict(initial=str(classes[candidates[0]]),
                               candidates=classes[candidates].tolist(), gap=float(gap[0]),
                               retrieved=bool(active[0]), changed=bool(pred[0] != candidates[0]),
                               evidence=evidence.tolist(), elapsed_ms=elapsed_ms)
    print(json.dumps(answer, ensure_ascii=False))


if __name__ == '__main__':
    main()
