# 少样本医学图像分类实验

原始数据分辨率 28×28，视觉骨干 biomed，处理设备 NVIDIA GeForce RTX 3060 Laptop GPU。
表中 Macro-F1、Accuracy、Balanced Accuracy、AUROC 为支持集种子平均值。
± 后为 Macro-F1 的样本标准差。差值区间见 `summary.csv`，反映支持集抽样变化。
批量路由计时仅含缓存特征上的检索与决策。

| 数据 | Shot | 方法 | Macro-F1 | Accuracy | Balanced Acc. | AUROC | Agent 检索率 |
|---|---:|---|---:|---:|---:|---:|---:|
| derma | 4 | Agent global | 26.29 ± 4.49 | 36.90 | 34.58 | 74.95 | 27.7% |
| derma | 4 | Agent paired | 26.27 ± 4.49 | 36.90 | 34.26 | 74.93 | 27.7% |
| derma | 4 | Always global | 26.94 ± 4.54 | 37.38 | 34.75 | 75.00 | 100.0% |
| derma | 4 | Always paired | 26.73 ± 4.50 | 37.46 | 33.49 | 74.91 | 100.0% |
| derma | 4 | BiomedCLIP linear | 26.16 ± 4.52 | 36.98 | 34.65 | 74.95 | 0.0% |
| derma | 4 | BiomedCLIP zero-shot | 17.90 ± 0.00 | 31.83 | 27.09 | 64.63 | 0.0% |
| derma | 4 | Cosine 5-NN | 25.28 ± 4.58 | 33.86 | 31.76 | 69.34 | 0.0% |
| derma | 4 | ImageNet ResNet-18 linear | 24.18 ± 3.54 | 35.12 | 32.98 | 73.27 | 0.0% |
| derma | 4 | LP++ (fixed epochs) | 28.15 ± 3.71 | 38.03 | 36.49 | 74.54 | 0.0% |
| derma | 4 | Linear SVM | 23.82 ± 4.78 | 34.26 | 34.72 | 74.74 | 0.0% |
| derma | 4 | Nearest prototype | 27.21 ± 4.41 | 36.07 | 34.25 | 74.89 | 0.0% |
| derma | 4 | Random gate paired | 26.20 ± 4.65 | 37.22 | 34.21 | 74.95 | 27.7% |
| derma | 4 | Ridge classifier | 25.50 ± 4.47 | 36.41 | 34.65 | 73.49 | 0.0% |
| derma | 4 | Tip-Adapter (fixed) | 26.79 ± 4.78 | 35.31 | 35.79 | 75.79 | 0.0% |
| derma | 4 | Tip-Adapter-F (single view) | 29.06 ± 5.32 | 42.71 | 35.58 | 77.00 | 0.0% |
| derma | 8 | Agent global | 33.15 ± 2.84 | 45.51 | 41.74 | 80.87 | 26.8% |
| derma | 8 | Agent paired | 33.18 ± 2.82 | 45.47 | 41.30 | 80.86 | 26.8% |
| derma | 8 | Always global | 32.78 ± 3.00 | 45.12 | 40.86 | 80.73 | 100.0% |
| derma | 8 | Always paired | 31.83 ± 2.11 | 43.85 | 38.87 | 80.46 | 100.0% |
| derma | 8 | BiomedCLIP linear | 33.18 ± 2.85 | 45.55 | 41.88 | 80.87 | 0.0% |
| derma | 8 | BiomedCLIP zero-shot | 17.90 ± 0.00 | 31.83 | 27.09 | 64.63 | 0.0% |
| derma | 8 | Cosine 5-NN | 29.18 ± 1.99 | 39.64 | 36.19 | 73.60 | 0.0% |
| derma | 8 | ImageNet ResNet-18 linear | 28.22 ± 2.36 | 38.69 | 40.36 | 77.03 | 0.0% |
| derma | 8 | LP++ (fixed epochs) | 32.85 ± 1.90 | 44.01 | 40.73 | 78.80 | 0.0% |
| derma | 8 | Linear SVM | 31.25 ± 3.29 | 43.88 | 43.14 | 80.36 | 0.0% |
| derma | 8 | Nearest prototype | 31.37 ± 2.17 | 42.82 | 39.44 | 80.18 | 0.0% |
| derma | 8 | Random gate paired | 32.73 ± 3.06 | 45.11 | 40.92 | 80.79 | 26.8% |
| derma | 8 | Ridge classifier | 32.11 ± 2.21 | 44.46 | 41.00 | 78.21 | 0.0% |
| derma | 8 | Tip-Adapter (fixed) | 31.89 ± 3.46 | 44.18 | 41.45 | 80.50 | 0.0% |
| derma | 8 | Tip-Adapter-F (single view) | 31.79 ± 2.88 | 42.40 | 40.16 | 80.08 | 0.0% |
| derma | 16 | Agent global | 36.94 ± 1.92 | 49.27 | 45.67 | 83.44 | 26.4% |
| derma | 16 | Agent paired | 37.13 ± 2.25 | 49.29 | 45.94 | 83.44 | 26.4% |
| derma | 16 | Always global | 35.74 ± 2.38 | 47.23 | 44.19 | 83.06 | 100.0% |
| derma | 16 | Always paired | 36.43 ± 2.32 | 48.07 | 44.91 | 83.21 | 100.0% |
| derma | 16 | BiomedCLIP linear | 36.66 ± 2.23 | 49.23 | 45.32 | 83.43 | 0.0% |
| derma | 16 | BiomedCLIP zero-shot | 17.90 ± 0.00 | 31.83 | 27.09 | 64.63 | 0.0% |
| derma | 16 | Cosine 5-NN | 32.58 ± 0.42 | 44.38 | 40.20 | 76.86 | 0.0% |
| derma | 16 | ImageNet ResNet-18 linear | 32.76 ± 1.63 | 45.74 | 43.72 | 80.59 | 0.0% |
| derma | 16 | LP++ (fixed epochs) | 35.82 ± 2.30 | 47.40 | 43.90 | 81.35 | 0.0% |
| derma | 16 | Linear SVM | 35.10 ± 2.68 | 48.78 | 46.34 | 83.01 | 0.0% |
| derma | 16 | Nearest prototype | 34.29 ± 1.41 | 45.28 | 42.89 | 82.17 | 0.0% |
| derma | 16 | Random gate paired | 36.26 ± 2.56 | 48.70 | 44.70 | 83.35 | 26.4% |
| derma | 16 | Ridge classifier | 34.87 ± 3.10 | 47.93 | 43.97 | 80.61 | 0.0% |
| derma | 16 | Tip-Adapter (fixed) | 34.23 ± 2.26 | 47.49 | 43.31 | 82.56 | 0.0% |
| derma | 16 | Tip-Adapter-F (single view) | 36.81 ± 1.64 | 47.85 | 44.16 | 82.73 | 0.0% |
| path | 4 | Agent global | 59.64 ± 2.20 | 67.14 | 62.04 | 93.21 | 26.1% |
| path | 4 | Agent paired | 59.61 ± 2.41 | 67.13 | 62.11 | 93.20 | 26.1% |
| path | 4 | Always global | 58.80 ± 1.79 | 66.42 | 61.38 | 93.09 | 100.0% |
| path | 4 | Always paired | 58.82 ± 2.43 | 66.45 | 61.44 | 93.09 | 100.0% |
| path | 4 | BiomedCLIP linear | 60.70 ± 2.87 | 67.86 | 62.81 | 93.24 | 0.0% |
| path | 4 | BiomedCLIP zero-shot | 26.52 ± 0.00 | 32.47 | 34.22 | 75.51 | 0.0% |
| path | 4 | Cosine 5-NN | 54.80 ± 1.18 | 62.93 | 57.86 | 88.69 | 0.0% |
| path | 4 | ImageNet ResNet-18 linear | 53.45 ± 4.19 | 61.51 | 54.56 | 89.27 | 0.0% |
| path | 4 | LP++ (fixed epochs) | 60.87 ± 5.34 | 66.59 | 62.53 | 92.93 | 0.0% |
| path | 4 | Linear SVM | 58.32 ± 2.99 | 66.62 | 61.72 | 92.65 | 0.0% |
| path | 4 | Nearest prototype | 60.31 ± 2.73 | 66.75 | 61.78 | 91.53 | 0.0% |
| path | 4 | Random gate paired | 60.21 ± 2.45 | 67.35 | 62.37 | 93.19 | 26.1% |
| path | 4 | Ridge classifier | 59.58 ± 3.06 | 66.87 | 61.89 | 91.59 | 0.0% |
| path | 4 | Tip-Adapter (fixed) | 53.25 ± 3.45 | 61.09 | 56.65 | 91.21 | 0.0% |
| path | 4 | Tip-Adapter-F (single view) | 62.57 ± 3.50 | 68.42 | 64.03 | 93.89 | 0.0% |
| path | 8 | Agent global | 67.46 ± 3.93 | 74.08 | 69.42 | 95.60 | 25.3% |
| path | 8 | Agent paired | 67.67 ± 3.65 | 74.19 | 69.51 | 95.60 | 25.3% |
| path | 8 | Always global | 65.97 ± 3.55 | 72.65 | 68.14 | 95.41 | 100.0% |
| path | 8 | Always paired | 66.45 ± 3.12 | 73.00 | 68.43 | 95.44 | 100.0% |
| path | 8 | BiomedCLIP linear | 67.62 ± 4.17 | 74.19 | 69.29 | 95.61 | 0.0% |
| path | 8 | BiomedCLIP zero-shot | 26.52 ± 0.00 | 32.47 | 34.22 | 75.51 | 0.0% |
| path | 8 | Cosine 5-NN | 62.26 ± 2.87 | 69.67 | 64.86 | 91.42 | 0.0% |
| path | 8 | ImageNet ResNet-18 linear | 59.72 ± 2.04 | 67.80 | 60.78 | 91.96 | 0.0% |
| path | 8 | LP++ (fixed epochs) | 67.28 ± 5.99 | 72.69 | 68.36 | 94.92 | 0.0% |
| path | 8 | Linear SVM | 65.91 ± 5.04 | 73.35 | 68.48 | 95.02 | 0.0% |
| path | 8 | Nearest prototype | 65.93 ± 3.65 | 72.32 | 67.50 | 93.60 | 0.0% |
| path | 8 | Random gate paired | 67.43 ± 3.54 | 73.95 | 69.13 | 95.57 | 25.3% |
| path | 8 | Ridge classifier | 67.20 ± 4.95 | 73.63 | 69.00 | 94.10 | 0.0% |
| path | 8 | Tip-Adapter (fixed) | 57.18 ± 4.84 | 65.62 | 61.64 | 92.58 | 0.0% |
| path | 8 | Tip-Adapter-F (single view) | 66.67 ± 5.60 | 73.17 | 67.85 | 95.72 | 0.0% |
| path | 16 | Agent global | 74.14 ± 2.62 | 80.28 | 74.98 | 97.15 | 26.8% |
| path | 16 | Agent paired | 74.39 ± 2.62 | 80.43 | 75.16 | 97.16 | 26.8% |
| path | 16 | Always global | 72.29 ± 1.88 | 78.64 | 73.28 | 96.94 | 100.0% |
| path | 16 | Always paired | 72.92 ± 1.50 | 79.14 | 73.81 | 96.97 | 100.0% |
| path | 16 | BiomedCLIP linear | 74.53 ± 2.98 | 80.44 | 75.16 | 97.17 | 0.0% |
| path | 16 | BiomedCLIP zero-shot | 26.52 ± 0.00 | 32.47 | 34.22 | 75.51 | 0.0% |
| path | 16 | Cosine 5-NN | 67.43 ± 3.04 | 74.41 | 68.81 | 93.56 | 0.0% |
| path | 16 | ImageNet ResNet-18 linear | 65.24 ± 2.14 | 73.47 | 65.70 | 93.95 | 0.0% |
| path | 16 | LP++ (fixed epochs) | 74.82 ± 3.28 | 80.09 | 75.22 | 97.10 | 0.0% |
| path | 16 | Linear SVM | 73.09 ± 3.35 | 79.93 | 74.15 | 96.62 | 0.0% |
| path | 16 | Nearest prototype | 70.94 ± 2.69 | 76.86 | 71.99 | 94.95 | 0.0% |
| path | 16 | Random gate paired | 74.00 ± 2.37 | 80.06 | 74.70 | 97.11 | 26.8% |
| path | 16 | Ridge classifier | 74.53 ± 3.81 | 80.58 | 75.34 | 96.09 | 0.0% |
| path | 16 | Tip-Adapter (fixed) | 61.10 ± 4.77 | 68.89 | 63.92 | 93.82 | 0.0% |
| path | 16 | Tip-Adapter-F (single view) | 71.73 ± 3.39 | 77.38 | 71.83 | 96.64 | 0.0% |
