# 少样本医学图像分类 Baseline 候选

## 已实现并评估的基线

课程要求在至少两套公开医学图像数据集上进行少样本评估，与至少五种已有方法比较，并检验能否达到或超过当前先进水平。下表登记了 BioDPP 和本轮新增的八种基线。九种方法均已在 PathMNIST 和 DermaMNIST-E 的 28×28 源图上评估，按同一 shot 和种子复用项目支持集及完整测试集。 [课程任务书](../task.txt) · [项目评估协议](../README.md)

| 编号 | 方法 | 项目状态 | 适合作为什么对照 | 接入成本 |
| --- | --- | --- | --- | --- |
| 已有 | **BioDPP（AAAI 2026）** | 已复刻，两套数据各跑 4-shot、5 个支持集种子，源图为 28×28。 | 冻结 BiomedCLIP，用分类和语义奖励训练文字提示，用来对比提示学习与按需检索。 [论文](https://doi.org/10.1609/aaai.v40i10.37751) · [作者代码](https://github.com/Miaopingyi/BioDPP) · [本项目结果](../baseline/README.md) | 已接入 |
| A | **Evi-Steer（MICCAI 2026）** | 两套数据已完成 4-shot、3 个种子。 [实测结果](../baseline/results/evi_steer-28/summary.csv) | 用不确定性调节视觉与文本证据，适合对比我们的按需检索。 [论文](https://papers.miccai.org/miccai-2026/0358-Paper2764.html) · [代码](https://github.com/HealthX-Lab/Evi-Steer) | 已接入 |
| B | **CLIP-SVD（TMLR 2026）** | 两套数据已完成 4-shot、3 个种子。 [实测结果](../baseline/results/clip_svd-28/summary.csv) | 微调骨干权重的奇异值，作为近期参数高效适配的性能对照。 [论文](https://openreview.net/forum?id=XYy8pwqwMR) · [代码](https://github.com/HealthX-Lab/CLIP-SVD) | 已接入 |
| C | **ProKeR（CVPR 2025）** | 两套数据已完成 4/8/16-shot、5 个种子。 [实测结果](../baseline/results/proker-28/summary.csv) | 用核方法结合支持集校正零样本预测，适合检验成对近邻规则的作用。 [代码](https://github.com/ybendou/ProKeR) | 已接入 |
| D | **BiomedCoOp（CVPR 2025）** | 两套数据已完成 4-shot、5 个种子。 [实测结果](../baseline/results/biomedcoop-28/summary.csv) | 用医学描述指导提示学习，与 BioDPP 比较不同提示学习策略。 [论文](https://arxiv.org/abs/2411.15232) · [训练器](https://github.com/HealthX-Lab/BiomedCoOp/tree/main/trainers/BiomedCoOp) | 已接入 |
| E | **CoCoOp（CVPR 2022）** | 两套数据已完成 4-shot、5 个种子。 [实测结果](../baseline/results/cocoop-28/summary.csv) | 为每张图生成与输入相关的提示，与按需检索比较逐图适配。 [论文](https://openaccess.thecvf.com/content/CVPR2022/html/Zhou_Conditional_Prompt_Learning_for_Vision-Language_Models_CVPR_2022_paper.html) · [医学训练器](https://github.com/HealthX-Lab/BiomedCoOp/tree/main/trainers/CoCoOp) | 已接入 |
| F | **GDA** | 两套数据已完成 4/8/16-shot、5 个种子。 [实测结果](../baseline/results/gda-28/summary.csv) | 用类均值和收缩共享协方差建模视觉特征，与零样本文本分数融合。 [参考实现](https://github.com/ybendou/ProKeR/blob/f2ecb3d2a0d7e0993f977e550286b34f06015edb/trainers/gda.py) | 已接入 |
| G | **CLIP-Adapter** | 两套数据已完成 4/8/16-shot、5 个种子。 [实测结果](../baseline/results/clip_adapter-28/summary.csv) | 用轻量视觉适配器调整冻结的 BiomedCLIP 特征。项目采用固定融合系数和单视图支持特征。 [医学训练器](https://github.com/HealthX-Lab/BiomedCoOp/tree/main/trainers/ClipAdapter) | 已接入 |
| H | **CoOp** | 两套数据已完成 4-shot、3 个种子。 [实测结果](../baseline/results/coop-28/summary.csv) | 为类别学习共享文本上下文，可与 CoCoOp 的逐图提示对照。 [作者代码](https://github.com/KaiyangZhou/CoOp) · [医学训练器](https://github.com/HealthX-Lab/BiomedCoOp/tree/main/trainers/CoOp) | 已接入 |

BioDPP 的 4-shot 平均 Macro-F1 / Accuracy 在 PathMNIST 是 **49.99% / 56.11%**，在 DermaMNIST-E 是 **24.01% / 47.17%**。 [BioDPP 汇总 CSV](../baseline/results/full28-4shot/summary.csv)

ProKeR、GDA 和 CLIP-Adapter 还完成了 DermaMNIST-E 原生 224×224 的 4/8/16-shot 评估，每个预算使用五个种子。 [ProKeR 224](../baseline/results/proker-224/summary.csv) · [GDA 224](../baseline/results/gda-224/summary.csv) · [CLIP-Adapter 224](../baseline/results/clip_adapter-224/summary.csv)

各方法的 Macro-F1、Accuracy 和同种子 Agent 分数已汇总。原有线性探针、Tip-Adapter、LP++ 等对照仍可从主实验报告查阅。 [九种基线对照表](../baseline/results/comparison.md) · [汇总 CSV](../baseline/results/comparison.csv) · [复跑说明](../baseline/README.md) · [原有主实验结果](../results/full28/report.md)

## Kvasir 和 OCTMNIST 备选方案

- **数据选 Kvasir 和 OCTMNIST。** 前者是 8 类消化内镜，后者是 4 类视网膜 OCT。两套数据均有 BioDPP、BiomedCoOp、CLIP-SVD 和 Evi-Steer 的数据适配器。4、8、16-shot 的训练量分别是 Kvasir 32、64、128 张和 OCTMNIST 16、32、64 张。首轮单种子可以先跑 8-shot。此前建议的 PathMNIST 与 DermaMNIST-E 可以作为后续主实验选项，接入这些仓库需适配数据划分。病理数据加载器 `CHMNIST` 对应另一套数据。 [BioDPP 数据说明](https://github.com/Miaopingyi/BioDPP/blob/main/docs/DATASETS.md) · [BiomedCoOp 数据和划分](https://github.com/IMPACT-L/BiomedCoOp/blob/main/assets/DATASETS.md) · [CLIP-SVD 数据](https://github.com/HealthX-Lab/CLIP-SVD/blob/main/assets/DATASETS.md) · [Evi-Steer 数据](https://github.com/HealthX-Lab/Evi-Steer/blob/main/assets/DATASETS.md)
- **先准备图像和固定划分清单。** BioDPP 的数据说明注明仓库未附图像和原始划分。BiomedCoOp 仓库附有 Kvasir 与 OCTMNIST 的 JSON 划分，可作为各方法重新评测时的共同协议。使用这些清单前应核对下载版本、样本路径和划分；BioDPP 在找不到 JSON 时会自行生成划分。 [BioDPP 数据说明](https://github.com/Miaopingyi/BioDPP/blob/main/docs/DATASETS.md) · [Kvasir 划分](https://github.com/IMPACT-L/BiomedCoOp/blob/main/data/Kvasir/split_Kvasir.json) · [OCTMNIST 划分](https://github.com/IMPACT-L/BiomedCoOp/blob/main/data/OCTMNIST/split_OCTMNIST.json)
- **单列验证标注开销。** BioDPP 这两个加载器从训练集每类抽 K 张，还从验证集每类抽 `min(K, 4)` 张。如使用后者选模型或调参，应计入项目的总标注预算，或在统一协议中关闭额外验证标签的使用。 [Kvasir 加载器](https://github.com/Miaopingyi/BioDPP/blob/main/datasets/kvasir.py) · [OCTMNIST 加载器](https://github.com/Miaopingyi/BioDPP/blob/main/datasets/octmnist.py)

核对过官方 Bash 入口和数据集名称。以下命令在仓库根目录、依赖和数据就绪后运行。此次核查覆盖代码与配置，尚待实际训练验证。 [训练脚本](https://github.com/Miaopingyi/BioDPP/blob/main/scripts/fewshot.sh) · [训练入口](https://github.com/Miaopingyi/BioDPP/blob/main/train.py)

```bash
bash scripts/fewshot.sh /path/to/data Kvasir 8 1
bash scripts/fewshot.sh /path/to/data OCTMNIST 8 1
```

## Agent 相关候选

| 候选 | 与课题的匹配程度和复现入口 |
| --- | --- |
| **Chen 等，ICIC 2025** | 题目最接近。两个 Agent 分别生成疾病属性和图像描述，再对比微调 CLIP，论文摘要明确报告四种医学图像数据集上的少样本分类。查到 Springer 正式出版页，尚未找到公开实现。 [论文](https://doi.org/10.1007/978-981-95-0036-9_40) |
| **TopoAgent，ECCV 2026** | 最接近可扩展的工具调用骨架。LangGraph 动态选择拓扑描述和参数，在 26 个分类数据集评估。原评估使用交叉验证和每数据集 500–7,500 样本的冻结基准，迁移到本题需替换少样本分类器和评测协议。 [论文](https://arxiv.org/abs/2606.29763) · [代码](https://github.com/gm3g11/TopoAgent) |
| **DermAgent，MICCAI 2026** | 皮肤病图像多工具 Agent，有 HAM10000 和 SNU 诊断评测脚本。诊断主实验采用零样本，可作为皮肤方向的 Agent 架构对照。 [论文](https://papers.miccai.org/miccai-2026/0263-Paper0286.html) · [代码](https://github.com/YizeezLiu/DermAgent) |
| **MMedAgent，Findings of EMNLP 2024** | 按任务调用专业工具，包含 BiomedCLIP 图像分类工具。可复用接口和基准思路，需添加固定 K-shot 适配。 [论文](https://aclanthology.org/2024.findings-emnlp.510/) · [代码](https://github.com/Wangyixinxin/MMedAgent) |
| **MedAgent-Pro，ICLR 2026** | 分阶段规划并调用视觉证据工具，适合参考流程，需建立同预算的闭集分类测试。 [论文及代码](https://github.com/jinlab-imvr/MedAgent-Pro) |
| **ToolSelect，2026 预印本** | 逐样本路由专业模型，对 Open-I、VinDr 等胸片诊断任务有实验。原方法在训练划分上训练路由器，少量参考例不能等同于少量训练标注。 [论文](https://arxiv.org/abs/2602.14901) |
| **MedPrompt，2026 期刊论文** | LLM 根据指令动态选择已训练的 CNN 权重。Few-shot 描述的是 LLM 提示，分类器使用任务数据训练。 [论文](https://doi.org/10.1016/j.bspc.2025.109251) |
| **Contrastive Agent Reasoning，MICCAI 2026** | 有代码的零样本 Agent 研究，关注视觉相近疾病的识别。适合作为单图推理对照。 [论文及代码](https://papers.miccai.org/miccai-2026/0145-Paper1616.html) |
| **GMAT，2025** | 多 Agent 生成临床描述，用于全切片图像分类。主要实验报告零样本和微调结果，输入粒度为全切片。 [论文](https://arxiv.org/abs/2508.01293) |

## 其他少样本医学分类对照

| 候选 | 适配方法及入口 |
| --- | --- |
| **TriCLIP，IJCAI 2026** | 医学提示、视觉证据和跨模态融合三阶段校准。1–16-shot 有公开结果，本次未核实公开训练代码。 [论文](https://ijcai.org/proceedings/2026/183) |
| **Biomed-DPT，2026** | 同时学习视觉和语言提示。 [论文](https://pubmed.ncbi.nlm.nih.gov/42024940/) · [代码](https://github.com/pengwei222/Biomed-DPT) |
| **BiomedAP，CVPR Workshop 2026** | 视觉与文本双锚点，门控融合。 [论文](https://openaccess.thecvf.com/content/CVPR2026W/Med-Reasoner/html/Tong_BiomedAP_A_Vision-Informed_Dual-Anchor_Framework_with_Gated_Cross-Modal_Fusion_for_CVPRW_2026_paper.html) · [代码](https://github.com/tongdiedie/BiomedAP) |
| **CBVLM，2025** | 用少量带标注示例，通过示例检索和两阶段概念预测分类。适合检验带解释的推理入口，复用时要核对概念标注的可用性和成本。 [论文](https://www.sciencedirect.com/science/article/pii/S0010482525014982) · [代码](https://github.com/CristianoPatricio/CBVLM) |
| **RALM-Path，2026** | 检索图文支持示例做病理少样本上下文推理。复用时须限制检索池的已标注样本总量。 [论文](https://doi.org/10.1007/s10791-026-10263-1) · [代码](https://github.com/ttchu1221/RALM-Path) |
| **GPT-4V 病理上下文学习，Nature Communications 2024** | CRC100K、PatchCamelyon、MHIST 三个公共任务，有示例挑选和评测代码。复现依赖旧模型版本，换模型后结果应以实际模型命名。 [论文](https://www.nature.com/articles/s41467-024-51465-9) · [代码](https://github.com/Dyke-F/GPT-4V-In-Context-Learning) |
| **MedFMC Baseline 与 Meta-Baseline，2023** | 两种方法均有作者代码和少样本索引，涵盖五个医学图像任务。适合作为另一条独立数据路线。 [论文](https://doi.org/10.1038/s41597-023-02460-0) · [代码](https://github.com/wllfore/MedFMC_fewshot_baseline) |
| **MedIMeta 线性探针与 ResNet 微调，2024** | 可直接比较不同预训练骨干、线性探针和常规微调。 [论文](https://arxiv.org/abs/2408.08058) · [代码](https://github.com/StefanoWoerner/medimeta-fsl-benchmark) |
| **HPF-Net，2026** | 基于 Fisher 信息选层和融合多尺度特征，在 MedIMeta 上做少样本评测。 [论文](https://doi.org/10.1186/s42492-026-00220-6) |
| **MedDATP，2026** | CLIP 域适配器加任务提示。 [论文](https://doi.org/10.1016/j.eswa.2026.133387) |
| **MedSetFeat++，2026** | 医学少样本分类的特征集合与注意力方法。 [论文](https://doi.org/10.1016/j.imavis.2025.105825) |
| **MedOptNet，IEEE/ACM TCBB** | 元学习，原研究覆盖 BreakHis、ISIC 2018 和宫颈细胞涂片。 [论文](https://doi.org/10.1109/TCBB.2023.3284846) |
| **PATE，MICCAI 2025** | 双编码器提示适配，面向胃癌病理切块。 [论文](https://papers.miccai.org/miccai-2025/0668-Paper2503.html) |
| **MM-Skin-FS，CVPR Workshop 2026** | 皮肤病任务的双视觉分支和元数据融合。若主实验预算限定为纯图像，应单列元数据条件。 [论文](https://openaccess.thecvf.com/content/CVPR2026W/PHAROS-AIF-MIH/html/Pani_Few-Shot_Learning_based_Multimodal_Skin_Lesion_Classification_CVPRW_2026_paper.html) · [代码](https://github.com/SaptarshiPani/MM-Skin-FS) |

## 通用同骨干对照

- **Tip-Adapter 与 Tip-Adapter-F**。用支持集特征缓存与文本相似度融合，分别保留无训练版和缓存微调版。 [论文](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/154_ECCV_2022_paper.php) · [医学实现入口](https://github.com/IMPACT-L/BiomedCoOp/tree/main/scripts/tip_adapter)
- **LP++ 与标准线性探针**。分别保留使用文本信息的轻量分类器，以及冻结视觉编码器后训练的线性分类器。 [LP++ 论文](https://openaccess.thecvf.com/content/CVPR2024/html/Huang_LP_A_Surprisingly_Strong_Linear_Probe_for_Few-Shot_CLIP_CVPR_2024_paper.html) · [医学实现入口](https://github.com/IMPACT-L/BiomedCoOp/tree/main/scripts)
- **CoOp、CoCoOp、KgCoOp、ProGrad、CLIP-Adapter**。作者仓库已有医学适配入口，可按实现时间选取。 [训练脚本](https://github.com/IMPACT-L/BiomedCoOp/tree/main/scripts)
- **冻结 BiomedCLIP 最近类原型**。将同类嵌入的均值用作距离分类，适合与检索工具共享编码器。 [原型分类原论文](https://proceedings.neurips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html) · [BiomedCLIP 权重](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224)
