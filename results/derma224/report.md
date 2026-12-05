# 少样本医学图像分类实验

原始数据分辨率 224×224，视觉骨干 biomed，处理设备 NVIDIA GeForce RTX 3060 Laptop GPU。
表中 Macro-F1、Accuracy、Balanced Accuracy、AUROC 为支持集种子平均值。
± 后为 Macro-F1 的样本标准差。差值区间见 `summary.csv`，反映支持集抽样变化。
批量路由计时仅含缓存特征上的检索与决策。

| 数据 | Shot | 方法 | Macro-F1 | Accuracy | Balanced Acc. | AUROC | Agent 检索率 |
|---|---:|---|---:|---:|---:|---:|---:|
| derma | 4 | Agent global | 26.20 ± 5.03 | 33.10 | 33.96 | 74.89 | 34.6% |
| derma | 4 | Agent paired | 26.22 ± 5.46 | 33.30 | 33.68 | 74.89 | 34.6% |
| derma | 4 | Always global | 24.80 ± 4.42 | 31.86 | 31.26 | 74.62 | 100.0% |
| derma | 4 | Always paired | 25.59 ± 5.17 | 32.57 | 31.34 | 74.71 | 100.0% |
| derma | 4 | BiomedCLIP linear | 25.78 ± 5.25 | 33.41 | 33.99 | 74.90 | 0.0% |
| derma | 4 | BiomedCLIP zero-shot | 14.02 ± 0.00 | 15.35 | 31.19 | 69.90 | 0.0% |
| derma | 4 | Cosine 5-NN | 24.08 ± 4.64 | 32.39 | 28.89 | 68.67 | 0.0% |
| derma | 4 | ImageNet ResNet-18 linear | 21.57 ± 2.04 | 31.90 | 29.66 | 69.85 | 0.0% |
| derma | 4 | LP++ (fixed epochs) | 29.94 ± 4.83 | 39.72 | 37.68 | 74.79 | 0.0% |
| derma | 4 | Linear SVM | 23.74 ± 4.89 | 30.69 | 35.77 | 74.62 | 0.0% |
| derma | 4 | Nearest prototype | 26.40 ± 4.95 | 33.01 | 32.64 | 74.41 | 0.0% |
| derma | 4 | Random gate paired | 25.56 ± 5.17 | 32.88 | 32.71 | 74.79 | 34.6% |
| derma | 4 | Ridge classifier | 24.84 ± 5.19 | 32.92 | 34.33 | 73.58 | 0.0% |
| derma | 4 | Tip-Adapter (fixed) | 22.08 ± 3.73 | 23.32 | 31.59 | 77.13 | 0.0% |
| derma | 4 | Tip-Adapter-F (single view) | 29.60 ± 1.96 | 42.99 | 37.96 | 76.79 | 0.0% |
| derma | 8 | Agent global | 33.77 ± 3.13 | 44.06 | 42.03 | 81.14 | 28.8% |
| derma | 8 | Agent paired | 33.90 ± 2.83 | 43.93 | 42.13 | 81.15 | 28.8% |
| derma | 8 | Always global | 32.98 ± 3.90 | 43.36 | 39.77 | 80.85 | 100.0% |
| derma | 8 | Always paired | 32.48 ± 3.78 | 42.08 | 39.10 | 80.75 | 100.0% |
| derma | 8 | BiomedCLIP linear | 33.77 ± 3.15 | 44.04 | 42.40 | 81.13 | 0.0% |
| derma | 8 | BiomedCLIP zero-shot | 14.02 ± 0.00 | 15.35 | 31.19 | 69.90 | 0.0% |
| derma | 8 | Cosine 5-NN | 29.48 ± 4.65 | 38.99 | 33.93 | 71.85 | 0.0% |
| derma | 8 | ImageNet ResNet-18 linear | 27.33 ± 2.73 | 37.23 | 39.24 | 76.89 | 0.0% |
| derma | 8 | LP++ (fixed epochs) | 34.57 ± 1.54 | 44.33 | 42.55 | 79.33 | 0.0% |
| derma | 8 | Linear SVM | 31.26 ± 2.08 | 40.30 | 43.60 | 80.50 | 0.0% |
| derma | 8 | Nearest prototype | 32.88 ± 3.27 | 42.26 | 39.41 | 80.06 | 0.0% |
| derma | 8 | Random gate paired | 33.48 ± 3.37 | 43.81 | 41.54 | 81.03 | 28.8% |
| derma | 8 | Ridge classifier | 33.07 ± 1.88 | 42.74 | 43.33 | 79.13 | 0.0% |
| derma | 8 | Tip-Adapter (fixed) | 27.00 ± 5.88 | 33.78 | 34.19 | 80.54 | 0.0% |
| derma | 8 | Tip-Adapter-F (single view) | 32.84 ± 1.54 | 44.45 | 41.85 | 80.88 | 0.0% |
| derma | 16 | Agent global | 38.25 ± 1.73 | 50.38 | 45.89 | 84.12 | 32.0% |
| derma | 16 | Agent paired | 37.88 ± 1.74 | 50.43 | 45.12 | 84.12 | 32.0% |
| derma | 16 | Always global | 37.15 ± 3.48 | 48.79 | 44.57 | 83.87 | 100.0% |
| derma | 16 | Always paired | 36.50 ± 3.51 | 49.03 | 43.07 | 83.91 | 100.0% |
| derma | 16 | BiomedCLIP linear | 38.57 ± 1.17 | 50.84 | 46.30 | 84.14 | 0.0% |
| derma | 16 | BiomedCLIP zero-shot | 14.02 ± 0.00 | 15.35 | 31.19 | 69.90 | 0.0% |
| derma | 16 | Cosine 5-NN | 32.40 ± 2.48 | 44.51 | 37.15 | 75.84 | 0.0% |
| derma | 16 | ImageNet ResNet-18 linear | 33.79 ± 2.74 | 46.91 | 45.41 | 81.44 | 0.0% |
| derma | 16 | LP++ (fixed epochs) | 38.17 ± 1.34 | 49.08 | 45.85 | 82.66 | 0.0% |
| derma | 16 | Linear SVM | 37.69 ± 1.49 | 50.69 | 48.63 | 83.60 | 0.0% |
| derma | 16 | Nearest prototype | 34.79 ± 1.59 | 46.45 | 41.25 | 82.30 | 0.0% |
| derma | 16 | Random gate paired | 37.75 ± 1.78 | 50.22 | 45.09 | 84.07 | 32.0% |
| derma | 16 | Ridge classifier | 38.43 ± 1.91 | 50.76 | 47.72 | 82.39 | 0.0% |
| derma | 16 | Tip-Adapter (fixed) | 30.14 ± 3.87 | 44.05 | 35.17 | 82.62 | 0.0% |
| derma | 16 | Tip-Adapter-F (single view) | 35.66 ± 1.07 | 46.98 | 45.35 | 83.04 | 0.0% |
