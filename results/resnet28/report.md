# 少样本医学图像分类实验

原始数据分辨率 28×28，视觉骨干 resnet，处理设备 NVIDIA GeForce RTX 3060 Laptop GPU。
表中 Macro-F1、Accuracy、Balanced Accuracy、AUROC 为支持集种子平均值。
± 后为 Macro-F1 的样本标准差。差值区间见 `summary.csv`，反映支持集抽样变化。
批量路由计时仅含缓存特征上的检索与决策。

| 数据 | Shot | 方法 | Macro-F1 | Accuracy | Balanced Acc. | AUROC | Agent 检索率 |
|---|---:|---|---:|---:|---:|---:|---:|
| derma | 4 | Agent global | 24.49 ± 3.69 | 35.82 | 33.06 | 73.27 | 25.7% |
| derma | 4 | Agent paired | 24.48 ± 3.61 | 35.79 | 33.20 | 73.27 | 25.7% |
| derma | 4 | Always global | 24.82 ± 4.12 | 36.56 | 32.99 | 73.13 | 100.0% |
| derma | 4 | Always paired | 24.98 ± 4.92 | 36.24 | 33.00 | 73.16 | 100.0% |
| derma | 4 | Cosine 5-NN | 21.65 ± 4.61 | 33.04 | 30.05 | 67.96 | 0.0% |
| derma | 4 | ImageNet ResNet-18 linear | 24.18 ± 3.54 | 35.12 | 32.98 | 73.27 | 0.0% |
| derma | 4 | Linear SVM | 23.57 ± 4.46 | 34.26 | 32.92 | 73.12 | 0.0% |
| derma | 4 | Nearest prototype | 24.29 ± 3.42 | 34.88 | 32.40 | 73.31 | 0.0% |
| derma | 4 | Random gate paired | 24.12 ± 3.85 | 35.31 | 32.69 | 73.22 | 25.7% |
| derma | 4 | Ridge classifier | 23.57 ± 3.04 | 34.57 | 33.01 | 72.00 | 0.0% |
| derma | 8 | Agent global | 27.89 ± 1.74 | 38.76 | 39.80 | 77.02 | 27.5% |
| derma | 8 | Agent paired | 28.05 ± 2.03 | 38.72 | 39.90 | 77.02 | 27.5% |
| derma | 8 | Always global | 27.13 ± 1.27 | 38.45 | 38.48 | 76.75 | 100.0% |
| derma | 8 | Always paired | 27.99 ± 1.99 | 38.91 | 39.72 | 76.99 | 100.0% |
| derma | 8 | Cosine 5-NN | 23.72 ± 2.45 | 35.83 | 33.73 | 69.80 | 0.0% |
| derma | 8 | ImageNet ResNet-18 linear | 28.22 ± 2.36 | 38.69 | 40.36 | 77.03 | 0.0% |
| derma | 8 | Linear SVM | 27.40 ± 1.70 | 36.81 | 40.70 | 77.12 | 0.0% |
| derma | 8 | Nearest prototype | 26.76 ± 1.61 | 36.93 | 38.01 | 75.28 | 0.0% |
| derma | 8 | Random gate paired | 28.11 ± 2.20 | 38.72 | 40.06 | 77.01 | 27.5% |
| derma | 8 | Ridge classifier | 28.82 ± 2.10 | 39.55 | 40.70 | 76.98 | 0.0% |
| derma | 16 | Agent global | 32.53 ± 2.11 | 45.74 | 43.36 | 80.57 | 28.2% |
| derma | 16 | Agent paired | 32.63 ± 1.74 | 45.84 | 43.37 | 80.57 | 28.2% |
| derma | 16 | Always global | 31.75 ± 1.44 | 45.39 | 42.21 | 80.31 | 100.0% |
| derma | 16 | Always paired | 31.72 ± 1.85 | 45.45 | 41.55 | 80.19 | 100.0% |
| derma | 16 | Cosine 5-NN | 27.74 ± 2.40 | 41.35 | 36.56 | 74.03 | 0.0% |
| derma | 16 | ImageNet ResNet-18 linear | 32.76 ± 1.63 | 45.74 | 43.72 | 80.59 | 0.0% |
| derma | 16 | Linear SVM | 31.84 ± 2.04 | 45.10 | 43.56 | 80.47 | 0.0% |
| derma | 16 | Nearest prototype | 28.73 ± 1.71 | 40.26 | 39.34 | 77.11 | 0.0% |
| derma | 16 | Random gate paired | 32.61 ± 1.52 | 45.77 | 43.27 | 80.46 | 28.2% |
| derma | 16 | Ridge classifier | 32.15 ± 1.83 | 46.17 | 42.22 | 80.16 | 0.0% |
| path | 4 | Agent global | 53.66 ± 3.74 | 61.52 | 54.66 | 89.26 | 26.0% |
| path | 4 | Agent paired | 53.49 ± 3.89 | 61.43 | 54.48 | 89.26 | 26.0% |
| path | 4 | Always global | 53.33 ± 3.26 | 61.10 | 54.09 | 89.19 | 100.0% |
| path | 4 | Always paired | 53.43 ± 3.59 | 61.28 | 54.29 | 89.24 | 100.0% |
| path | 4 | Cosine 5-NN | 49.93 ± 4.84 | 57.26 | 50.77 | 84.79 | 0.0% |
| path | 4 | ImageNet ResNet-18 linear | 53.45 ± 4.19 | 61.51 | 54.56 | 89.27 | 0.0% |
| path | 4 | Linear SVM | 51.95 ± 4.63 | 61.26 | 54.30 | 88.88 | 0.0% |
| path | 4 | Nearest prototype | 52.69 ± 3.96 | 60.19 | 53.00 | 87.50 | 0.0% |
| path | 4 | Random gate paired | 53.48 ± 4.08 | 61.42 | 54.49 | 89.26 | 26.0% |
| path | 4 | Ridge classifier | 54.03 ± 3.76 | 62.39 | 55.06 | 88.09 | 0.0% |
| path | 8 | Agent global | 59.85 ± 2.16 | 67.80 | 60.78 | 91.95 | 25.0% |
| path | 8 | Agent paired | 60.05 ± 2.05 | 67.96 | 60.94 | 91.96 | 25.0% |
| path | 8 | Always global | 59.60 ± 2.09 | 67.39 | 60.39 | 91.89 | 100.0% |
| path | 8 | Always paired | 60.16 ± 2.11 | 67.98 | 60.91 | 91.94 | 100.0% |
| path | 8 | Cosine 5-NN | 55.26 ± 3.54 | 62.35 | 55.86 | 88.18 | 0.0% |
| path | 8 | ImageNet ResNet-18 linear | 59.72 ± 2.04 | 67.80 | 60.78 | 91.96 | 0.0% |
| path | 8 | Linear SVM | 58.30 ± 2.57 | 67.97 | 60.38 | 91.43 | 0.0% |
| path | 8 | Nearest prototype | 58.48 ± 1.88 | 65.72 | 59.05 | 89.31 | 0.0% |
| path | 8 | Random gate paired | 59.89 ± 2.08 | 67.87 | 60.85 | 91.96 | 25.0% |
| path | 8 | Ridge classifier | 59.96 ± 3.24 | 68.66 | 61.17 | 91.11 | 0.0% |
| path | 16 | Agent global | 64.53 ± 2.09 | 72.79 | 65.01 | 93.92 | 24.6% |
| path | 16 | Agent paired | 64.59 ± 2.12 | 72.94 | 65.04 | 93.92 | 24.6% |
| path | 16 | Always global | 62.69 ± 3.71 | 70.91 | 63.13 | 93.65 | 100.0% |
| path | 16 | Always paired | 62.95 ± 3.52 | 71.31 | 63.38 | 93.70 | 100.0% |
| path | 16 | Cosine 5-NN | 59.04 ± 1.75 | 66.69 | 59.60 | 89.76 | 0.0% |
| path | 16 | ImageNet ResNet-18 linear | 65.24 ± 2.14 | 73.47 | 65.70 | 93.95 | 0.0% |
| path | 16 | Linear SVM | 63.81 ± 1.79 | 73.36 | 64.83 | 93.35 | 0.0% |
| path | 16 | Nearest prototype | 62.40 ± 3.03 | 70.33 | 62.76 | 90.60 | 0.0% |
| path | 16 | Random gate paired | 64.58 ± 2.08 | 72.84 | 65.01 | 93.88 | 24.6% |
| path | 16 | Ridge classifier | 65.06 ± 1.86 | 73.82 | 65.72 | 92.85 | 0.0% |
