# 少样本基线对照

每格为 Macro-F1 / Accuracy，单位为百分比。同一格内按对应支持集种子取平均。
括号中的 n 是种子数；未加括号的格使用五个种子。`—` 表示该设置暂无运行结果。
逐行汇总附有相同种子的成对检索 Agent 结果。 [汇总 CSV](comparison.csv) · [实验说明](../README.md)

## 28×28 源图

| 方法 | PathMNIST 4-shot | PathMNIST 8-shot | PathMNIST 16-shot | DermaMNIST-E 4-shot | DermaMNIST-E 8-shot | DermaMNIST-E 16-shot |
|---|---:|---:|---:|---:|---:|---:|
| [BioDPP](full28-4shot/summary.csv) | 49.99 / 56.11 | — | — | 24.01 / 47.17 | — | — |
| [BiomedCoOp](biomedcoop-28/summary.csv) | 58.64 / 65.18 | — | — | 18.84 / 51.05 | — | — |
| [CoCoOp](cocoop-28/summary.csv) | 49.37 / 56.32 | — | — | 18.84 / 23.73 | — | — |
| [CoOp](coop-28/summary.csv) | 56.15 / 63.32 (n=3) | — | — | 22.02 / 23.83 (n=3) | — | — |
| [ProKeR](proker-28/summary.csv) | 60.15 / 67.14 | 66.91 / 73.01 | 76.11 / 81.81 | 26.61 / 38.44 | 32.12 / 44.38 | 35.95 / 48.44 |
| [GDA](gda-28/summary.csv) | 58.47 / 64.21 | 68.86 / 74.32 | 77.00 / 81.71 | 27.09 / 38.64 | 34.34 / 46.68 | 36.85 / 47.65 |
| [CLIP-Adapter](clip_adapter-28/summary.csv) | 27.79 / 34.41 | 28.47 / 34.93 | 30.01 / 35.88 | 18.54 / 33.22 | 19.58 / 34.26 | 21.07 / 35.39 |
| [Evi-Steer](evi_steer-28/summary.csv) | 63.92 / 72.32 (n=3) | — | — | 26.08 / 31.61 (n=3) | — | — |
| [CLIP-SVD](clip_svd-28/summary.csv) | 63.98 / 70.97 (n=3) | — | — | 24.84 / 27.77 (n=3) | — | — |

## 224×224 源图

| 方法 | DermaMNIST-E 4-shot | DermaMNIST-E 8-shot | DermaMNIST-E 16-shot |
|---|---:|---:|---:|
| [ProKeR](proker-224/summary.csv) | 25.98 / 33.49 | 33.41 / 43.03 | 38.19 / 50.42 |
| [GDA](gda-224/summary.csv) | 26.74 / 30.95 | 34.43 / 42.09 | 38.35 / 48.15 |
| [CLIP-Adapter](clip_adapter-224/summary.csv) | 16.60 / 19.03 | 17.98 / 21.63 | 21.60 / 26.99 |
