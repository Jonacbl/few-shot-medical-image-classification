"""Measure warmed single-image latency on deterministic samples of the test images."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from .agent import candidate_pairs, gaps, route
from .experiment import write_csv
from .medical_data import MedicalData, load_encoder
from .predict import image_feature


METHODS = ('Linear', 'Always global', 'Agent global', 'Agent paired')


def classify(array, method, snapshot, model, preprocess, device, backbone, size):
    x = image_feature(Image.fromarray(array), model, preprocess, device, backbone, size)
    scores = x @ snapshot['coefficients'].T + snapshot['intercept']
    if method == 'Linear':
        return int(scores.argmax(axis=1)[0]), False
    pairs = candidate_pairs(scores)
    active = (np.ones(1, dtype=bool) if method == 'Always global'
              else gaps(scores, pairs) <= snapshot['gate'])
    paired = method == 'Agent paired'
    margin = float(snapshot['margin' if paired else 'global_margin'])
    _, predictions, _, _ = route(scores, x, snapshot['support'], snapshot['support_labels'],
                                 active, margin, paired)
    return int(predictions[0]), bool(active[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('--datasets', nargs='+', choices=['path', 'derma'], default=['path', 'derma'])
    parser.add_argument('--count', type=int, default=128)
    parser.add_argument('--shot', type=int, default=4)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    args = parser.parse_args()
    if args.count < 1:
        parser.error('count must be positive')
    torch.set_num_threads(2)
    model, preprocess, backbone = None, None, None
    device = torch.device(args.device)
    results = []
    for name in args.datasets:
        path = args.result / 'models' / f'{name}-{args.shot}shot-seed{args.seed}.npz'
        with np.load(path, allow_pickle=False) as file:
            snapshot = dict(file)
        if backbone != str(snapshot['backbone']):
            backbone = str(snapshot['backbone'])
            model, preprocess, _ = load_encoder(backbone, device)
        size = int(snapshot['size'])
        images = MedicalData(name, size).images('test')
        rng = np.random.default_rng(2026)
        indices = rng.choice(len(images), size=min(args.count, len(images)), replace=False)
        for index in indices[:10]:
            classify(images[index], 'Agent paired', snapshot, model, preprocess, device, backbone, size)
        timings = {method: [] for method in METHODS}
        calls = dict.fromkeys(METHODS, 0)
        for index in indices:
            array = np.array(images[index])
            for method in rng.permutation(METHODS):
                start = perf_counter()
                _, called = classify(array, method, snapshot, model, preprocess, device, backbone, size)
                timings[method].append(1000 * (perf_counter() - start))
                calls[method] += called
        for method in METHODS:
            values = timings[method]
            results.append(dict(dataset=name, shot=args.shot, seed=args.seed, method=method,
                                images=len(values), calls=calls[method], mean_ms=np.mean(values),
                                p95_ms=np.percentile(values, 95)))
        print(f'{name}: timed {len(indices)} single images per method', flush=True)
    write_csv(args.result / 'latency.csv', results)


if __name__ == '__main__':
    main()
