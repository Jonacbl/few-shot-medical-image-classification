# 少样本分类基线

[跨方法对照表](results/comparison.md)汇总各数据集、分辨率和标注预算的 Macro-F1 与 Accuracy。`comparison.csv` 还记录每行使用的种子 ID 和完全配对的成对检索 Agent 分数。各运行目录保留训练配置、逐种子指标、逐类召回、混淆矩阵和逐图预测。本项目新增基线的共享训练入口是 `src.baseline.run_baseline`。

```powershell
$prPython = '.\.venv-cuda\Scripts\python.exe'
& $prPython -m src.baseline.run_baseline --method proker --output baseline/results/proker-28
& $prPython -m src.baseline.run_baseline --method evi_steer --shots 4 --seeds 11 22 33 --output baseline/results/evi_steer-28
& $prPython -m src.baseline.report
```

`--method` 接受 `proker`、`gda`、`clip_adapter`、`coop`、`cocoop`、`biomedcoop`、`evi_steer` 和 `clip_svd`。默认运行 PathMNIST 与 DermaMNIST-E 的完整测试集，使用 28×28 源图、4/8/16-shot 和五个支持集种子。运行原生 224×224 DermaMNIST-E 时指定 `--datasets derma --size 224 --reference results/derma224`，并为该运行选单独的输出目录。图像基线可用 `--microbatch` 控制显存占用，保留上游的逻辑批量大小。

| 基线 | 采用的实现与实验设置 |
| --- | --- |
| ProKeR | 按作者核残差公式拟合。使用支持集内部留一预测选 RBF 的 β 和正则系数 λ。 [作者代码](https://github.com/ybendou/ProKeR/blob/f2ecb3d2a0d7e0993f977e550286b34f06015edb/trainers/proker.py) |
| GDA | 使用类别均值与收缩共享协方差，在支持集内部留一预测选与零样本文本分数的融合权重。 [参考实现](https://github.com/ybendou/ProKeR/blob/f2ecb3d2a0d7e0993f977e550286b34f06015edb/trainers/gda.py) |
| CLIP-Adapter | 两层视觉适配器，融合系数固定为 0.5，运行采用缓存的单视图支持特征。 [医学实现](https://github.com/HealthX-Lab/BiomedCoOp/blob/23710b0b867e8cb4a5ea95b0ccbaa5e35203db0d/trainers/ClipAdapter/clip_adapter_biomedclip.py) |
| CoOp、CoCoOp | 复用本机的冻结 BiomedCLIP。CoOp 优化共享提示，CoCoOp 的小网络为每张图生成提示偏移。CoCoOp 批量计算短文本并在 CUDA 上使用混合精度推理。 [参考代码](https://github.com/HealthX-Lab/BiomedCoOp/tree/23710b0b867e8cb4a5ea95b0ccbaa5e35203db0d/trainers) |
| BiomedCoOp | 保留语义一致性和筛选教师后的蒸馏。DermaMNIST-E 使用作者的皮肤镜教师描述及权重。PathMNIST 使用本项目的 H&E 描述，损失权重借用作者的 CHMNIST 配置。 [参考实现](https://github.com/HealthX-Lab/BiomedCoOp/blob/23710b0b867e8cb4a5ea95b0ccbaa5e35203db0d/trainers/BiomedCoOp/biomedcoop_biomedclip.py) |
| Evi-Steer | 两个编码器中各 11 层使用秩为 4 的证据适配，保留跨模态证据门控和 Gamma KL 正则。复用本机 OpenCLIP 的等价前向。训练使用自动混合精度和梯度累积。 [作者实现](https://github.com/HealthX-Lab/Evi-Steer/tree/39e8e561e102337da1c2820a143e2e1ada59fd65/trainers) |
| CLIP-SVD | 两个编码器都对注意力和 MLP 投影做全秩分解，只更新奇异值，评测前将分解后的线性层合并。PathMNIST 和 DermaMNIST-E 的学习率分别沿用作者 CHMNIST、LungColon 配置。训练使用自动混合精度和梯度累积。 [作者代码](https://github.com/HealthX-Lab/CLIP-SVD/tree/fd0983746065ffbf5432ab3a3e465ba896f25d87) |

这些结果属于现有划分和标注预算下的适配评估。所有使用额外调参的基线都在支持集内部完成选择。其余方法使用固定训练计划和末轮参数。不同种子数的结果可通过汇总 CSV 中各自的同种子 Agent 分数核对。

## BioDPP

按 BioDPP（AAAI 2026）公开训练器实现，并接入项目的 PathMNIST 和 DermaMNIST-E。模型冻结 BiomedCLIP，只训练四个共享提示向量，共 3,072 个参数。训练损失包含分类交叉熵、教师描述的语义一致性、筛选教师后的类别分数蒸馏，以及带指数滑动平均基准的奖励损失。推理时直接用学到的文字特征与图像特征计算类别分数。 [论文](https://doi.org/10.1609/aaai.v40i10.37751) · [官方训练器](https://github.com/Miaopingyi/BioDPP/blob/main/trainers/biodpp.py) · [官方配置](https://github.com/Miaopingyi/BioDPP/blob/main/configs/few_shot.yaml)

## 运行与验收

在项目根目录执行。先按[主 README](../README.md)完成 28×28 主实验，以复用其支持集索引、数据归档和 BiomedCLIP 权重。

```powershell
$prPython = '.\.venv\Scripts\python.exe'
& $prPython -m src.baseline.biodpp --output baseline/results/full28-4shot
& $prPython -m src.baseline.predict_biodpp '你的病理图像.png' --model baseline/results/full28-4shot/models/path-4shot-seed11.npz
```

默认跑两个数据集的完整测试集，4-shot、五个支持种子、100 轮。`--shots 4 8 16` 可扩展到其他标注预算。已有 DermaMNIST-E 原生 224×224 参考实验时，可指定 `--datasets derma --size 224 --reference results/derma224 --output baseline/results/derma224-4shot`。每轮支持集索引来自 `--reference` 的清单，种子同时控制训练批次顺序和随机裁剪。

结果目录包含 `summary.csv`、`episodes.csv`、`recall.csv`、`confusion.json`、各轮训练损失、测试样本分数及单图推理快照。`summary.csv` 使用相同支持种子与已有成对检索 Agent 配对。分数均在程序完成拟合后用公开测试标签计算。

## 本机 4-shot 结果

RTX 3060 完成了两个数据集各五个种子、每个种子 100 轮训练。表中是五个种子的平均值，支持索引和测试标签已逐轮与项目原有实验核对。

| 28×28 源图 | 测试图数 | BioDPP Macro-F1 | BioDPP Accuracy | 成对检索 Agent Macro-F1 | 成对检索 Agent Accuracy |
|---|---:|---:|---:|---:|---:|
| PathMNIST | 7,180 | 49.99% | 56.11% | 59.61% | 67.13% |
| DermaMNIST-E | 1,511 | 24.01% | 47.17% | 26.27% | 36.90% |

[汇总结果](results/full28-4shot/summary.csv) · [逐种子结果](results/full28-4shot/episodes.csv)

## 与作者实验的设置对应

- 保留作者配置的上下文初始化、四个提示位置、四项损失及权重、每类 50 条提示、SGD、batch size 4、训练随机裁剪、100 轮和末轮权重。将作者修改版 OpenCLIP 的提示输入适配到本机 OpenCLIP 的 BiomedBERT `inputs_embeds` 接口。
- DermaMNIST-E 使用作者的 7 类教师描述，每类 50 条，按项目标签顺序映射。PathMNIST 使用随目录提供的 H&E 教师描述，由类别级描述与表述模板组合生成。两套模板均独立于测试样本。作者教师模板源文件 SHA-256 为 `176e4b0dafc0d9e71da9f9622145eb0d5cebd655a85a70e9b57812b1fabae4ea`。 [作者模板](https://github.com/Miaopingyi/BioDPP/blob/main/trainers/prompt_templates.py)
- 正式训练使用项目的同预算支持集和固定测试划分，无额外验证标注。训练用 FP32；测试复用项目现有的冻结图像特征，以匹配项目的评测预处理。默认运行的 28×28 源图在输入 BiomedCLIP 前缩放至 224×224。报告应把本目录的结果描述为同预算适配实验。

作者代码及教师模板的许可见 [LICENSE-BioDPP](../src/baseline/LICENSE-BioDPP)。
