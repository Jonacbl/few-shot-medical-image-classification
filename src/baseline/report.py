"""Collect saved baseline summaries into resolution-specific comparison tables."""

import argparse
import csv
import json
from pathlib import Path

from ..experiment import write_csv
from ..medical_data import ROOT


DISPLAY = {
    'biodpp': 'BioDPP', 'biomedcoop': 'BiomedCoOp', 'cocoop': 'CoCoOp', 'coop': 'CoOp',
    'proker': 'ProKeR', 'gda': 'GDA', 'clip_adapter': 'CLIP-Adapter',
    'evi_steer': 'Evi-Steer', 'clip_svd': 'CLIP-SVD',
}
DATASETS = {'path': 'PathMNIST', 'derma': 'DermaMNIST-E'}


def collect(directory):
    for run in sorted(directory.iterdir()):
        if not run.is_dir() or not all((run / filename).is_file() for filename in ('config.json', 'summary.csv', 'episodes.csv')):
            continue
        config = json.loads((run / 'config.json').read_text(encoding='utf-8'))
        method = config.get('method', 'biodpp' if run.name == 'full28-4shot' else None)
        if method not in DISPLAY:
            continue
        with (run / 'episodes.csv').open(encoding='utf-8-sig', newline='') as stream:
            episodes = list(csv.DictReader(stream))
        with (run / 'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream):
                key = row['dataset'], row['shot']
                seeds = sorted(int(r['seed']) for r in episodes if (r['dataset'], r['shot']) == key)
                if len(seeds) != int(row['seeds']) or len(set(seeds)) != len(seeds):
                    raise ValueError(f'Inconsistent seed counts in {run.name} {key}')
                yield dict(method=DISPLAY[method], source_resolution=config['size'],
                           dataset=DATASETS[row['dataset']], shot=int(row['shot']),
                           seeds=len(seeds), seed_ids=' '.join(map(str, seeds)),
                           macro_f1=float(row['macro_f1']), accuracy=float(row['accuracy']),
                           agent_paired_macro_f1=float(row['agent_paired_macro_f1']),
                           agent_paired_accuracy=float(row['agent_paired_accuracy']),
                           run=run.name, epochs=config.get('settings', config).get('epochs'))


def pair(row):
    return f'{100 * row["macro_f1"]:.2f} / {100 * row["accuracy"]:.2f}'


def markdown(rows):
    lines = ['# 少样本基线对照', '',
             '每格为 Macro-F1 / Accuracy，单位为百分比。同一格内按对应支持集种子取平均。',
             '括号中的 n 是种子数；未加括号的格使用五个种子。`—` 表示该设置暂无运行结果。',
             '逐行汇总附有相同种子的成对检索 Agent 结果。 [汇总 CSV](comparison.csv) · [实验说明](../README.md)', '']
    for size in sorted({r['source_resolution'] for r in rows}):
        run = [row for row in rows if row['source_resolution'] == size]
        keys = [(dataset, shot) for dataset in DATASETS.values() for shot in (4, 8, 16)
                if any(r['dataset'] == dataset and r['shot'] == shot for r in run)]
        lookup = {}
        for row in run:
            key = row['method'], row['dataset'], row['shot']
            if key in lookup:
                raise ValueError(f'Multiple result summaries for {size} {key}')
            lookup[key] = row
        names = [method for method in DISPLAY.values() if any(r['method'] == method for r in run)]
        lines.extend([f'## {size}×{size} 源图', '',
                      '| 方法 | ' + ' | '.join(f'{name} {shot}-shot' for name, shot in keys) + ' |',
                      '|---|' + '---:|' * len(keys)])
        for method in names:
            cells = []
            for dataset, shot in keys:
                row = lookup.get((method, dataset, shot))
                cells.append(pair(row) + (f' (n={row["seeds"]})' if row['seeds'] != 5 else '') if row else '—')
            source = next(r['run'] for r in run if r['method'] == method)
            lines.append(f'| [{method}]({source}/summary.csv) | ' + ' | '.join(cells) + ' |')
        lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=ROOT / 'baseline/results')
    args = parser.parse_args()
    rows = sorted(collect(args.directory), key=lambda r: (r['source_resolution'], r['method'], r['dataset'], r['shot']))
    if not rows:
        raise ValueError('No completed baseline summaries found')
    content = markdown(rows)
    write_csv(args.directory / 'comparison.csv', rows)
    (args.directory / 'comparison.md').write_text(content.rstrip() + '\n', encoding='utf-8', newline='\n')
    print(f'{len(rows)} dataset/shot summaries in {args.directory}')


if __name__ == '__main__':
    main()
