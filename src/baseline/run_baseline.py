"""Evaluate one literature baseline with the project's shared support sets."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix
from threadpoolctl import threadpool_limits
import torch
from torch.nn import functional as F
from torchvision.transforms import (Compose, InterpolationMode, RandomHorizontalFlip,
                                    RandomResizedCrop, ToTensor)

from ..experiment import measure, write_csv
from ..medical_data import BIOMED_REVISION, ROOT, MedicalData, features, load_encoder
from .biodpp import read_supports
from .biodpp_model import teacher_embeddings
from .feature_methods import ClipAdapter, gda, proker
from .image_methods import image_episode
from .prompt_methods import BiomedCoOp, ConditionalPrompt


METHODS = {
    'proker': {'epochs': 0, 'batch_size': 0},
    'clip_adapter': {'epochs': 20, 'batch_size': 32, 'lr': 0.01, 'view': 'center'},
    'cocoop': {'epochs': 10, 'batch_size': 1, 'lr': 0.001, 'view': 'random_crop'},
    'coop': {'epochs': 100, 'batch_size': 32, 'lr': 0.002, 'view': 'random_crop'},
    'biomedcoop': {'epochs': 100, 'batch_size': 4, 'lr': 0.0025, 'view': 'random_crop'},
    'evi_steer': {'epochs': 100, 'batch_size': 16, 'microbatch': 4, 'lr': 0.00075, 'view': 'crop_flip'},
    'clip_svd': {'epochs': 100, 'batch_size': 32, 'microbatch': 4, 'lr': 0.007, 'view': 'crop_flip'},
    'gda': {'epochs': 0, 'batch_size': 0},
}
IMAGE_METHODS = ('evi_steer', 'clip_svd')
TRAINING_FREE = {'proker': proker, 'gda': gda}


def make_model(name, data, backbone, tokenizer, text, teachers):
    if name == 'clip_adapter':
        return ClipAdapter(text, backbone.logit_scale.detach().exp())
    if name == 'biomedcoop':
        return BiomedCoOp(backbone, tokenizer, data.name, data.classes, teachers)
    return ConditionalPrompt(backbone, tokenizer, data.classes, conditional=name == 'cocoop')


def fit_feature_model(name, model, backbone, train, labels, images, transform, config, device):
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    lr = config['lr']
    optimizer = (torch.optim.SGD(params, lr=lr) if name == 'clip_adapter' else
                 torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=5e-4))
    epochs = config['epochs']
    losses = []
    for epoch in range(epochs):
        optimizer.param_groups[0]['lr'] = (1e-5 if epoch == 0 else
                                          lr * (1 + math.cos(math.pi * (epoch - 1) / epochs)) / 2)
        total = torch.zeros((), device=device)
        for rows in torch.randperm(len(train)).split(config['batch_size']):
            if images is None:
                vectors = train[rows.to(device)]
            else:
                batch = torch.stack([transform(images[i]) for i in rows]).to(device)
                with torch.no_grad():
                    vectors = F.normalize(backbone.encode_image(batch).float(), dim=-1)
            target = labels[rows.to(device)]
            optimizer.zero_grad(set_to_none=True)
            loss = (model.training_loss(vectors, target) if name == 'biomedcoop' else
                    F.cross_entropy(model(vectors), target))
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(rows)
        mean = float(total / len(train))
        if not math.isfinite(mean):
            raise RuntimeError(f'Nonfinite loss on epoch {epoch + 1}')
        losses.append({'epoch': epoch + 1, 'loss': mean, 'lr': optimizer.param_groups[0]['lr']})
    return losses


def predict_features(name, model, query, device):
    with torch.no_grad():
        if name == 'cocoop':
            with torch.autocast(device_type=device.type, enabled=device.type == 'cuda'):
                return torch.cat([model(batch).float().cpu() for batch in query.split(48)]).numpy()
        return model(query).float().cpu().numpy()


def read_reference(args):
    config = json.loads((args.reference / 'config.json').read_text(encoding='utf-8'))
    if config['size'] != args.size or config['max_test'] is not None:
        raise ValueError('Reference must have the same raw resolution and the complete test split')
    with (args.reference / 'episodes.csv').open(encoding='utf-8-sig', newline='') as file:
        return {(r['dataset'], int(r['shot']), int(r['seed'])): r for r in csv.DictReader(file)
                if r['method'] == 'Agent paired'}


def summarize(rows):
    results = []
    for dataset, shot in sorted({(r['dataset'], r['shot']) for r in rows}):
        group = [r for r in rows if (r['dataset'], r['shot']) == (dataset, shot)]
        fields = ('macro_f1', 'accuracy', 'balanced_accuracy', 'macro_auroc',
                  'agent_paired_macro_f1', 'agent_paired_accuracy')
        means = {key: np.mean([r[key] for r in group]) for key in fields}
        results.append(dict(method=group[0]['method'], dataset=dataset, shot=shot, seeds=len(group),
                            **means, macro_f1_sd=np.std([r['macro_f1'] for r in group], ddof=1)
                            if len(group) > 1 else '',
                            macro_f1_minus_agent=means['macro_f1'] - means['agent_paired_macro_f1']))
    return results


def run_dataset(args, config, reference, data, backbone, preprocess, tokenizer, device, svd_layers):
    name = args.method
    supports = read_supports(data, args.reference)
    trial_keys = [(shot, seed) for shot in args.shots for seed in args.seeds]
    missing = [key for key in trial_keys if key not in supports or (data.name, *key) not in reference]
    if missing:
        raise ValueError(f'{data.name} reference lacks paired support sets {missing}')
    image_based = name in IMAGE_METHODS
    if image_based:
        test_indices = np.arange(len(data.images('test')))
    else:
        cached = features(data, supports, 'biomed', device, batch_size=32)
        test_indices = cached['test_indices']
        if name not in TRAINING_FREE:
            text = torch.as_tensor(cached['text'], device=device)
            query = torch.as_tensor(cached['test'], device=device)
    teachers = None
    if name == 'biomedcoop':
        overrides = None
        if data.name == 'derma':
            source = Path(__file__).with_name('biomedcoop_derma_nevus.json')
            overrides = json.loads(source.read_text(encoding='utf-8'))
        teachers = teacher_embeddings(backbone, tokenizer, data, device, overrides)
    if name not in TRAINING_FREE:
        augmentations = [RandomResizedCrop(224, interpolation=InterpolationMode.BICUBIC)]
        if image_based:
            augmentations.append(RandomHorizontalFlip())
        transform = Compose([*augmentations, ToTensor(), preprocess.transforms[-1]])
    trials = []
    for shot, seed in trial_keys:
        torch.manual_seed(seed)
        support = supports[shot, seed]
        labels = data.train_y[support]
        stem = f'{data.name}-{shot}shot-seed{seed}'
        print(f'{name} {stem}', flush=True)
        if image_based:
            task_config = config | {'lr': 0.003} if name == 'clip_svd' and data.name == 'derma' else config
            scores, history, state = image_episode(name, data, backbone, tokenizer, support,
                                                   task_config, device, preprocess, transform, svd_layers)
            details = {'final_loss': history[-1]['loss']}
        else:
            train = cached['train'][np.searchsorted(cached['indices'], support)]
            if name in TRAINING_FREE:
                scores, details = TRAINING_FREE[name](train, labels, cached['test'], cached['text'])
            else:
                model = make_model(name, data, backbone, tokenizer, text, teachers).to(device)
                images = ([Image.fromarray(data.images('train')[i]).convert('RGB') for i in support]
                          if config['view'] == 'random_crop' else None)
                history = fit_feature_model(name, model, backbone, torch.as_tensor(train, device=device),
                                            torch.as_tensor(labels, device=device), images, transform, config, device)
                scores = predict_features(name, model, query, device)
                details = {'final_loss': history[-1]['loss']}
                state = {key: p.detach().cpu() for key, p in model.named_parameters() if p.requires_grad}
        if name not in TRAINING_FREE:
            write_csv(args.output / 'training' / f'{stem}.csv', history)
            torch.save(state, args.output / 'models' / f'{stem}.pt')
        if not np.isfinite(scores).all():
            raise RuntimeError(f'Nonfinite predictions for {name} {stem}')
        trials.append((shot, seed, stem, scores, details))

    # Support-only fitting and prediction finish before loading any official test labels.
    truth = data.test_labels()[test_indices]
    episodes, recalls, confusions = [], [], []
    for shot, seed, stem, scores, details in trials:
        predicted = scores.argmax(axis=1)
        metrics, recall = measure(truth, predicted, scores, predicted, len(data.classes))
        metrics = {key: metrics[key] for key in ('accuracy', 'macro_f1', 'balanced_accuracy', 'macro_auroc')}
        ref = reference[data.name, shot, seed]
        common = dict(method=name, dataset=data.name, shot=shot, seed=seed)
        episodes.append(dict(**common, test_size=len(truth), **metrics,
                             agent_paired_macro_f1=float(ref['macro_f1']),
                             agent_paired_accuracy=float(ref['accuracy']), **details))
        recalls.extend(dict(**common, label=label, recall=value) for label, value in zip(data.classes, recall))
        matrix = confusion_matrix(truth, predicted, labels=np.arange(len(data.classes)))
        confusions.append(dict(**common, labels=data.classes, counts=matrix.tolist()))
        np.savez_compressed(args.output / 'predictions' / f'{stem}.npz', test_index=test_indices, y=truth,
                            scores=scores, prediction=predicted, support_indices=supports[shot, seed])
        print(f'  {stem} Macro-F1 {metrics["macro_f1"]:.4f} Accuracy {metrics["accuracy"]:.4f}', flush=True)
    return episodes, recalls, confusions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=METHODS, required=True)
    parser.add_argument('--datasets', nargs='+', choices=('path', 'derma'), default=['derma', 'path'])
    parser.add_argument('--shots', nargs='+', type=int, default=[4, 8, 16])
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument('--size', type=int, choices=(28, 224), default=28)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--microbatch', type=int, help='Reduce peak memory for Evi-Steer or CLIP-SVD')
    parser.add_argument('--reference', type=Path, default=ROOT / 'results/full28')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    for key in ('datasets', 'shots', 'seeds'):
        vals = getattr(args, key)
        if len(set(vals)) != len(vals):
            parser.error(f'{key} must be unique')
    if min(args.shots) < 1 or (args.epochs is not None and (args.epochs < 1 or args.method in TRAINING_FREE)):
        parser.error('positive shots and optional epochs for trainable methods are required')
    config = METHODS[args.method].copy()
    if args.epochs is not None:
        config['epochs'] = args.epochs
    if args.microbatch is not None:
        if args.method not in IMAGE_METHODS or args.microbatch < 1:
            parser.error('microbatch requires an image baseline and a positive value')
        config['microbatch'] = args.microbatch
    if args.method == 'clip_svd':
        config['derma_lr'] = 0.003
    reference = read_reference(args)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    for child in ('models', 'predictions', 'training'):
        (args.output / child).mkdir(parents=True, exist_ok=True)
    document = vars(args) | dict(reference=str(args.reference.resolve()), output=str(args.output.resolve()),
                                 settings=config, checkpoint=BIOMED_REVISION, validation_labels=0,
                                 torch=torch.__version__)
    (args.output / 'config.json').write_text(json.dumps(document, indent=2), encoding='utf-8')
    backbone, preprocess, tokenizer = None, None, None
    if args.method not in TRAINING_FREE:
        backbone, preprocess, tokenizer = load_encoder('biomed', device)
        backbone.requires_grad_(False).eval()
    svd_layers = []
    if args.method == 'clip_svd':
        from .clip_svd import install
        svd_layers = install(backbone)
    episodes, recalls, confusions = [], [], []
    with threadpool_limits(limits=2):
        for key in args.datasets:
            data = MedicalData(key, args.size)
            result = run_dataset(args, config, reference, data, backbone, preprocess, tokenizer, device, svd_layers)
            for collection, rows in zip((episodes, recalls, confusions), result):
                collection.extend(rows)
            write_csv(args.output / 'episodes.csv', episodes)
            write_csv(args.output / 'summary.csv', summarize(episodes))
            write_csv(args.output / 'recall.csv', recalls)
            (args.output / 'confusion.json').write_text(json.dumps(confusions, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
