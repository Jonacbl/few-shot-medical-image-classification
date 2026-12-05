# BioDPP 少样本分类基线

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
