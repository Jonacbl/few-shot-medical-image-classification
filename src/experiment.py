"""Run the shared-support few-shot evaluation and export an inference snapshot."""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import softmax
from scipy.stats import t
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score, roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from .agent import (baseline_scores, calibrate, candidate_pairs, gaps, linear_head,
                    lp_plus_plus_scores, route, trained_cache_scores)
from .medical_data import BIOMED, BIOMED_REVISION, MedicalData, features


GLOBAL = 'Agent global'
PAIRED = 'Agent paired'
FULL_GLOBAL = 'Always global'
FULL_PAIRED = 'Always paired'
RANDOM = 'Random gate paired'


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as file:
        output = csv.DictWriter(file, fieldnames=list(rows[0]))
        output.writeheader()
        output.writerows(rows)


def measure(y, prediction, scores, initial, classes):
    labels = np.arange(classes)
    recall = recall_score(y, prediction, labels=labels, average=None, zero_division=0)
    try:
        auc = roc_auc_score(y, softmax(scores, axis=1), multi_class='ovr', labels=labels)
    except ValueError:
        auc = float('nan')  # A partial smoke test can omit classes.
    corrected = int(np.sum((initial != y) & (prediction == y)))
    spoiled = int(np.sum((initial == y) & (prediction != y)))
    return dict(accuracy=accuracy_score(y, prediction),
                macro_f1=f1_score(y, prediction, labels=labels, average='macro', zero_division=0),
                balanced_accuracy=float(recall.mean()), macro_auroc=auc,
                corrected=corrected, spoiled=spoiled, net_corrected=corrected - spoiled), recall


def evaluate_episode(data, embeds, resnet, support, shot, seed, fraction, output, backbone):
    x = embeds['train'][np.searchsorted(embeds['indices'], support)]
    q, text = embeds['test'], embeds['text']
    labels = data.train_y[support]
    visual = 'BiomedCLIP linear' if backbone == 'biomed' else 'ImageNet ResNet-18 linear'
    outputs = {name: (scores, scores.argmax(axis=1), 0, float('nan'))
               for name, scores in baseline_scores(x, labels, q, text, visual).items()}
    if len(text):
        scores = trained_cache_scores(x, labels, q, text)
        outputs['Tip-Adapter-F (single view)'] = (scores, scores.argmax(axis=1), 0, float('nan'))
        scores = lp_plus_plus_scores(x, labels, q, text)
        outputs['LP++ (fixed epochs)'] = (scores, scores.argmax(axis=1), 0, float('nan'))
    if resnet is not None:
        r = resnet['train'][np.searchsorted(resnet['indices'], support)]
        scores = linear_head(r, labels).decision_function(resnet['test'])
        outputs['ImageNet ResNet-18 linear'] = (scores, scores.argmax(axis=1), 0, float('nan'))
    base = outputs[visual][0]
    pairs = candidate_pairs(base)
    calibration = calibrate(x, labels, fraction)
    active = gaps(base, pairs) <= calibration.gate
    random = np.zeros(len(q), dtype=bool)
    random[np.random.default_rng(seed).choice(len(q), active.sum(), replace=False)] = True
    all_queries = np.ones(len(q), dtype=bool)
    variants = [(GLOBAL, active, False), (PAIRED, active, True), (FULL_GLOBAL, all_queries, False),
                (FULL_PAIRED, all_queries, True), (RANDOM, random, True)]
    for name, mask, paired in variants:
        threshold = calibration.paired_margin if paired else calibration.global_margin
        begin = perf_counter()
        scores, prediction, _, _ = route(base, q, x, labels, mask, threshold, paired)
        control_ms = 1000 * (perf_counter() - begin) / len(q)
        outputs[name] = (scores, prediction, int(mask.sum()), control_ms)

    inference = output / 'models' / f'{data.name}-{shot}shot-seed{seed}.npz'
    head = linear_head(x, labels)
    np.savez(inference, coefficients=head.coef_, intercept=head.intercept_, support=x,
             support_labels=labels, support_indices=support, classes=data.classes,
             size=data.size, gate=calibration.gate, margin=calibration.paired_margin,
             global_margin=calibration.global_margin, backbone=backbone)
    return outputs, pairs, active, calibration


def run_dataset(name, args, output, device):
    data = MedicalData(name, args.size)
    supports = {(k, s): data.support(k, s) for k in args.shots for s in args.seeds}
    support_manifest = [dict(shot=k, seed=s, indices=indices.tolist(),
                             labels=data.train_y[indices].tolist(), units=data.groups[indices].tolist())
                        for (k, s), indices in supports.items()]
    (output / f'{name}-supports.json').write_text(json.dumps(support_manifest, indent=2), encoding='utf-8')
    embeds = features(data, supports, args.backbone, device, args.batch_size, args.max_test)
    resnet = (features(data, supports, 'resnet', device, args.batch_size, args.max_test)
              if args.resnet and args.backbone == 'biomed' else None)
    # Compute every episode and lock its predictions before opening the official test labels.
    episodes = {(k, s): evaluate_episode(data, embeds, resnet, ids, k, s, args.route_fraction, output, args.backbone)
                for (k, s), ids in supports.items()}
    y = data.test_labels()[embeds['test_indices']]
    result, recalls, diagnostics, matrices = [], [], [], []
    classes = len(data.classes)
    for (k, s), (outputs, pairs, active, calibration) in episodes.items():
        initial = pairs[:, 0]
        mistakes = initial != y
        recoverable = mistakes & (pairs[:, 1] == y)
        diagnostic = dict(dataset=name, shot=k, seed=s, test_size=len(y),
                          mistakes=int(mistakes.sum()), recoverable=int(recoverable.sum()),
                          routed_recoverable=int((recoverable & active).sum()),
                          loo_calls=calibration.loo_calls, gate=calibration.gate,
                          global_margin=calibration.global_margin, paired_margin=calibration.paired_margin)
        diagnostics.append(diagnostic)
        saved = dict(test_index=embeds['test_indices'], y=y, top_two=pairs, routed=active)
        common = dict(dataset=name, shot=k, seed=s)
        for index, (method, (scores, prediction, calls, time_ms)) in enumerate(outputs.items()):
            values, recall = measure(y, prediction, scores, initial, classes)
            result.append(dict(**common, method=method, test_size=len(y), calls=calls,
                               call_rate=calls / len(y), control_ms_per_image=time_ms, **values))
            recalls.extend(dict(**common, method=method, label=label, recall=value)
                           for label, value in zip(data.classes, recall))
            matrix = confusion_matrix(y, prediction, labels=np.arange(classes))
            matrices.append(dict(**common, method=method, labels=list(data.classes), counts=matrix.tolist()))
            saved[f'prediction_{index}'] = prediction
        saved['methods'] = np.asarray(list(outputs))
        np.savez_compressed(output / 'predictions' / f'{name}-{k}shot-seed{s}.npz', **saved)
        agent_row = next(row for row in result[-len(outputs):] if row['method'] == PAIRED)
        print(f'{name} {k}-shot seed {s}: paired Macro-F1 {agent_row["macro_f1"]:.4f}, '
              f'calls {agent_row["calls"]}/{len(y)}, net {agent_row["net_corrected"]:+d}', flush=True)
    return result, recalls, diagnostics, matrices


def aggregate(rows):
    summary = []
    groups = sorted({(r['dataset'], r['shot'], r['method']) for r in rows})
    by_episode = {(r['dataset'], r['shot'], r['seed'], r['method']): r for r in rows}
    for data, shot, method in groups:
        observations = [r for r in rows if (r['dataset'], r['shot'], r['method']) == (data, shot, method)]
        values = np.array([r['macro_f1'] for r in observations])
        std = values.std(ddof=1) if len(values) > 1 else float('nan')
        delta = values - np.array([by_episode[data, shot, r['seed'], PAIRED]['macro_f1'] for r in observations])
        half_width = (t.ppf(0.975, len(delta) - 1) * delta.std(ddof=1) / np.sqrt(len(delta))
                      if len(delta) > 1 else float('nan'))
        summary.append(dict(dataset=data, shot=shot, method=method, seeds=len(values),
                            macro_f1_mean=values.mean(), macro_f1_sd=std,
                            paired_minus_method=-delta.mean(),
                            paired_minus_method_ci_low=-delta.mean() - half_width,
                            paired_minus_method_ci_high=-delta.mean() + half_width,
                            **{f'{key}_mean': np.mean([r[key] for r in observations]) for key in
                               ('accuracy', 'balanced_accuracy', 'macro_auroc', 'call_rate',
                                'corrected', 'spoiled', 'net_corrected', 'control_ms_per_image')}))
    return summary


def report(output, config, summary):
    md = ['# 少样本医学图像分类实验', '',
          f'原始数据分辨率 {config["size"]}×{config["size"]}，视觉骨干 {config["backbone"]}，'
          f'处理设备 {config["device_name"]}。',
          '表中 Macro-F1、Accuracy、Balanced Accuracy、AUROC 为支持集种子平均值。',
          '± 后为 Macro-F1 的样本标准差。差值区间见 `summary.csv`，反映支持集抽样变化。',
          '批量路由计时仅含缓存特征上的检索与决策。', '',
          '| 数据 | Shot | 方法 | Macro-F1 | Accuracy | Balanced Acc. | AUROC | Agent 检索率 |',
          '|---|---:|---|---:|---:|---:|---:|---:|']
    for row in summary:
        spread = f' ± {100 * row["macro_f1_sd"]:.2f}' if row['seeds'] > 1 else ''
        cells = [row['dataset'], row['shot'], row['method'], f'{100 * row["macro_f1_mean"]:.2f}{spread}',
                 f'{100 * row["accuracy_mean"]:.2f}', f'{100 * row["balanced_accuracy_mean"]:.2f}',
                 f'{100 * row["macro_auroc_mean"]:.2f}', f'{100 * row["call_rate_mean"]:.1f}%']
        md.append('| ' + ' | '.join(map(str, cells)) + ' |')
    (output / 'report.md').write_text('\n'.join(md) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=['path', 'derma'], default=['path', 'derma'])
    parser.add_argument('--shots', nargs='+', type=int, default=[4, 8, 16])
    parser.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33, 44, 55])
    parser.add_argument('--size', type=int, choices=[224, 28], default=224)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--route-fraction', type=float, default=0.30)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--backbone', choices=['biomed', 'resnet'], default='biomed')
    parser.add_argument('--max-test', type=int, help='Limit test rows for an explicitly partial smoke test')
    parser.add_argument('--resnet', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.shots) < 4 or not 0 < args.route_fraction < 1:
        parser.error('shots must be at least four and route-fraction must be strictly between zero and one')
    if args.batch_size < 1 or (args.max_test is not None and args.max_test < 1):
        parser.error('batch-size and max-test must be positive')
    output = args.output.resolve()
    for child in ('models', 'predictions'):
        (output / child).mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    device_name = torch.cuda.get_device_name() if device.type == 'cuda' else 'CPU'
    config = vars(args) | dict(output=str(output), device_name=device_name, torch=torch.__version__,
                               biomedclip=BIOMED, checkpoint_revision=BIOMED_REVISION)
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    results, recalls, diagnostics, matrices = [], [], [], []
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        for name in args.datasets:
            rows, per_class, diagnostic, confusion = run_dataset(name, args, output, device)
            results.extend(rows)
            recalls.extend(per_class)
            diagnostics.extend(diagnostic)
            matrices.extend(confusion)
            write_csv(output / 'episodes.csv', results)
            write_csv(output / 'recall.csv', recalls)
            write_csv(output / 'routing.csv', diagnostics)
            (output / 'confusion.json').write_text(json.dumps(matrices, indent=2), encoding='utf-8')
            summary = aggregate(results)
            write_csv(output / 'summary.csv', summary)
            report(output, config, summary)


if __name__ == '__main__':
    main()
