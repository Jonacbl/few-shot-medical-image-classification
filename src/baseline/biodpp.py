"""Train and evaluate BioDPP on the project's existing support manifests."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix
import torch
from torch.nn import functional as F
from torchvision.transforms import Compose, InterpolationMode, RandomResizedCrop, ToTensor

from ..experiment import measure, write_csv
from ..medical_data import BIOMED_REVISION, ROOT, MedicalData, features, load_encoder
from .biodpp_model import BioDPP, teacher_embeddings


def read_supports(data, reference):
    manifest = json.loads((reference / f'{data.name}-supports.json').read_text(encoding='utf-8'))
    supports = {}
    for row in manifest:
        shot, seed = row['shot'], row['seed']
        indices = np.asarray(row['indices'], dtype=np.int64)
        if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(data.train_y)):
            raise ValueError(f'Invalid support indices for {data.name}, {shot}-shot, seed {seed}')
        labels = data.train_y[indices]
        units = data.groups[indices]
        if (not np.array_equal(labels, row['labels']) or not np.array_equal(units, row['units'])
                or len(np.unique(units)) != len(indices)
                or not np.all(np.bincount(labels, minlength=len(data.classes)) == shot)):
            raise ValueError(f'Support manifest disagrees with {data.name}, {shot}-shot, seed {seed}')
        supports[shot, seed] = indices
    return supports


def train(model, images, labels, transform, seed, epochs):
    torch.manual_seed(seed)
    device = model.context.device
    optimizer = torch.optim.SGD([model.context], lr=0.0025, momentum=0.9, weight_decay=5e-4)
    labels = torch.as_tensor(labels, device=device)
    history = []
    for epoch in range(epochs):
        optimizer.param_groups[0]['lr'] = (0.00001 if epoch == 0 else
                                          0.0025 * (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2)
        order = torch.randperm(len(images))
        accumulated = torch.zeros(5, device=device)
        for batch_indices in order.split(4):
            batch = torch.stack([transform(images[index]) for index in batch_indices]).to(device)
            with torch.no_grad():
                image_features = F.normalize(model.backbone.encode_image(batch).float(), dim=-1)
            optimizer.zero_grad(set_to_none=True)
            losses = model.losses(image_features, labels[batch_indices.to(device)])
            losses[0].backward()
            optimizer.step()
            accumulated += losses.detach() * len(batch_indices)
        values = (accumulated / len(images)).tolist()
        if not all(math.isfinite(value) for value in values):
            raise RuntimeError(f'Nonfinite BioDPP loss at epoch {epoch + 1}')
        history.append(dict(epoch=epoch + 1, lr=optimizer.param_groups[0]['lr'],
                            **dict(zip(('total', 'ce', 'sccm', 'kdsp', 'policy'), values))))
        if epoch == 0 or (epoch + 1) % 25 == 0:
            print(f'  epoch {epoch + 1}/{epochs}, loss {values[0]:.4f}', flush=True)
    return history


def run_dataset(args, name, backbone, preprocess, tokenizer, device):
    data = MedicalData(name, args.size)
    supports = read_supports(data, args.reference)
    combinations = [(shot, seed) for shot in args.shots for seed in args.seeds]
    missing = [key for key in combinations if key not in supports]
    if missing:
        raise ValueError(f'{data.name} reference lacks support sets {missing}')
    test = features(data, supports, 'biomed', device, batch_size=32)
    test_images = torch.as_tensor(test['test'], device=device)
    teacher = teacher_embeddings(backbone, tokenizer, data, device)
    normalizer = preprocess.transforms[-1]
    transform = Compose([RandomResizedCrop(224, interpolation=InterpolationMode.BICUBIC),
                         ToTensor(), normalizer])

    trials = []
    for shot, seed in combinations:
        print(f'{data.name} {shot}-shot seed {seed}', flush=True)
        support = supports[shot, seed]
        images = [Image.fromarray(data.images('train')[idx]).convert('RGB') for idx in support]
        model = BioDPP(backbone, tokenizer, data.classes, teacher)
        history = train(model, images, data.train_y[support], transform, seed, args.epochs)
        with torch.no_grad():
            text = model.text_features()
            scores = (model.scale * (test_images @ text.T)).cpu().numpy()
        stem = f'{name}-{shot}shot-seed{seed}'
        write_csv(args.output / 'training' / f'{stem}.csv', history)
        np.savez(args.output / 'models' / f'{stem}.npz', text=text.cpu().numpy(),
                 context=model.context.detach().cpu().numpy(), classes=data.classes,
                 scale=model.scale.cpu().numpy(), size=data.size, support_indices=support)
        trials.append((shot, seed, stem, scores))

    # Read test labels only after all fits and scored predictions for this dataset are complete.
    truth = data.test_labels()[test['test_indices']]
    rows, recalls, confusions = [], [], []
    for shot, seed, stem, scores in trials:
        predicted = scores.argmax(axis=1)
        metrics, recall = measure(truth, predicted, scores, predicted, len(data.classes))
        common = dict(dataset=name, shot=shot, seed=seed)
        rows.append(dict(**common, test_size=len(truth), **{metric: metrics[metric] for metric in
                         ('accuracy', 'macro_f1', 'balanced_accuracy', 'macro_auroc')}))
        recalls.extend(dict(**common, label=label, recall=score) for label, score in zip(data.classes, recall))
        matrix = confusion_matrix(truth, predicted, labels=np.arange(len(data.classes)))
        confusions.append(dict(**common, labels=list(data.classes), counts=matrix.tolist()))
        np.savez_compressed(args.output / 'predictions' / f'{stem}.npz', test_index=test['test_indices'],
                            y=truth, scores=scores, prediction=predicted)
        print(f'  {stem}: Macro-F1 {metrics["macro_f1"]:.4f}, Accuracy {metrics["accuracy"]:.4f}',
              flush=True)
    return rows, recalls, confusions


def summarize(rows, reference):
    import csv

    with (reference / 'episodes.csv').open(encoding='utf-8-sig', newline='') as file:
        agents = {(r['dataset'], int(r['shot']), int(r['seed'])): r
                  for r in csv.DictReader(file) if r['method'] == 'Agent paired'}
    summary = []
    for dataset, shot in sorted({(r['dataset'], r['shot']) for r in rows}):
        group = [r for r in rows if (r['dataset'], r['shot']) == (dataset, shot)]
        f1 = np.array([r['macro_f1'] for r in group])
        agent_rows = [agents[dataset, shot, r['seed']] for r in group]
        paired = np.array([float(r['macro_f1']) for r in agent_rows])
        summary.append(dict(dataset=dataset, shot=shot, seeds=len(group), macro_f1=f1.mean(),
                            macro_f1_sd=f1.std(ddof=1) if len(f1) > 1 else '',
                            accuracy=np.mean([r['accuracy'] for r in group]),
                            agent_paired_macro_f1=np.mean(paired),
                            agent_paired_accuracy=np.mean([float(r['accuracy']) for r in agent_rows]),
                            biodpp_minus_agent=(f1 - paired).mean()))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=('path', 'derma'), default=['derma', 'path'])
    parser.add_argument('--shots', nargs='+', type=int, default=[4])
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--size', type=int, choices=(28, 224), default=28)
    parser.add_argument('--reference', type=Path, default=ROOT / 'results/full28')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    if args.epochs < 1 or min(args.shots) < 1:
        parser.error('epochs and shots must be positive')
    for key in ('datasets', 'shots', 'seeds'):
        values = getattr(args, key)
        if len(set(values)) != len(values):
            parser.error(f'{key} must be unique')
    reference = json.loads((args.reference / 'config.json').read_text(encoding='utf-8'))
    if reference['size'] != args.size or reference['max_test'] is not None:
        parser.error('the reference must use the same raw resolution and the complete test split')
    torch.set_num_threads(2)
    device = torch.device(args.device)
    for child in ('models', 'predictions', 'training'):
        (args.output / child).mkdir(parents=True, exist_ok=True)
    config = vars(args) | dict(reference=str(args.reference.resolve()), output=str(args.output.resolve()),
                               checkpoint=BIOMED_REVISION, train_batch_size=4, precision='fp32',
                               validation_labels=0, torch=torch.__version__)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    backbone, preprocess, tokenizer = load_encoder('biomed', device)
    results, recalls, confusions = [], [], []
    for dataset in args.datasets:
        rows, per_class, matrices = run_dataset(args, dataset, backbone, preprocess, tokenizer, device)
        results.extend(rows)
        recalls.extend(per_class)
        confusions.extend(matrices)
        write_csv(args.output / 'episodes.csv', results)
        write_csv(args.output / 'summary.csv', summarize(results, args.reference))
        write_csv(args.output / 'recall.csv', recalls)
        (args.output / 'confusion.json').write_text(json.dumps(confusions, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
