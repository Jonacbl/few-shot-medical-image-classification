# 基于竞争类别对照检索的少样本医学图像分类

## 研究问题

医学图像的标注依赖专业知识，每类可能只有几张可用的标注图像。这个课程项目研究的是一个闭集少样本分类问题：每类只提供 4、8 或 16 张有标签的训练图像，给定一张未见过的病理切块或皮肤镜图像，预测它在对应数据集中的类别。

研究问题是：当 BiomedCLIP 线性探针对前两名类别的打分接近时，只检索这两个类别的带标签样本，能否纠正部分错误，并比对每张图都做检索减少调用？实验用 Macro-F1、准确率、检索率和延迟衡量这种取舍。课程目标和评估要求见 [任务说明](task.txt)。

## 方法

1. 用冻结的 BiomedCLIP 编码图像，由线性探针给出初判及候选类别分数。
2. 单智能体根据前两类的分差决定是否检索。触发时，从两个候选类各取两张最相似的支持图像。
3. 当第二候选类的近邻证据达到改判条件时输出第二类，其余情况保留初判。路由和改判阈值均通过支持集内的留一验证估计。

## 实验结果

主实验使用 28×28 源图，按 BiomedCLIP 的预处理流程缩放至 224×224。PathMNIST 包含 9 类结直肠组织切块，测试集有 7,180 张。DermaMNIST-E 包含 7 类皮肤病灶，测试集有 1,511 张。下表为五个支持集种子的 Macro-F1 均值和成对检索触发率。

| 数据集 | 每类样本数 | BiomedCLIP 线性探针 | 成对检索 Agent | 检索率 |
|---|---:|---:|---:|---:|
| PathMNIST | 4 | 60.70% | 59.61% | 26.1% |
| PathMNIST | 8 | 67.62% | 67.67% | 25.3% |
| PathMNIST | 16 | 74.53% | 74.39% | 26.8% |
| DermaMNIST-E | 4 | 26.16% | 26.27% | 27.7% |
| DermaMNIST-E | 8 | 33.18% | 33.18% | 26.8% |
| DermaMNIST-E | 16 | 36.66% | 37.13% | 26.4% |

成对检索只在约四分之一的图像上触发，相比线性探针的 Macro-F1 变化因数据集和标注预算而异。4-shot 下，两个数据集的 Tip-Adapter-F 均取得更高的 Macro-F1。现有实验尚不足以确认达到 SOTA。 [28×28 实验报告](results/full28/report.md) · [配对差值与区间](results/full28/summary.csv)

DermaMNIST-E 还使用相同的支持索引和测试样本做了原生 224×224 对照。BioDPP、ProKeR、Evi-Steer、CLIP-SVD 等论文基线的适配设置和实测结果在基线目录汇总。 [DermaMNIST-E 原生 224×224 对照](results/derma224/report.md) · [论文基线汇总](baseline/results/comparison.md) · [基线复跑说明](baseline/README.md)

## 项目结构

```text
.
├── src/
│   ├── agent.py                # 分类器、检索与改判
│   ├── medical_data.py         # 数据读取、特征提取与缓存
│   ├── download_data.py        # 下载数据集
│   ├── download_model.py       # 下载 BiomedCLIP 权重
│   ├── experiment.py           # 运行少样本实验并导出结果
│   ├── predict.py              # 单图分类
│   ├── benchmark_latency.py    # 测量单图延迟
│   └── baseline/               # BioDPP 训练、推理及教师描述
├── results/                    # 主实验报告与结果
├── baseline/                   # BioDPP 运行说明与结果
├── docs/                       # 文献调研资料
│   ├── Baseline候选.md          # 候选基线与实验计划
│   └── 医学图像分类文献调研.xlsx  # 文献调研表
├── data/                       # 下载后的数据集，本地生成
├── .cache/                     # 权重及特征缓存，本地生成
├── setup.ps1                   # 创建环境并安装依赖
├── requirements.txt            # Python 依赖
└── task.txt                    # 课程任务说明
```

## 运行

克隆仓库后，在项目根目录打开 PowerShell。需要可运行的 Python 和支持 CUDA 的 NVIDIA GPU。脚本会创建虚拟环境并安装依赖，随后下载公开数据和 BiomedCLIP 权重。

```powershell
.\setup.ps1
$prPython = '.\.venv\Scripts\python.exe'
& $prPython -m src.download_data --size 28
& $prPython -m src.download_model
& $prPython -m src.experiment --size 28 --output results/full28
& $prPython -m src.benchmark_latency results/full28
```

若已安装 CUDA 版 PyTorch 和 torchvision，可运行 `.\setup.ps1 -Python '已有环境的 python.exe 路径' -ReuseCuda`，并将 `$prPython` 改为 `'.\.venv-cuda\Scripts\python.exe'`。若 Hugging Face 下载端点出现连接问题，可通过 `& $prPython -m src.download_model --modelscope` 获取同一份权重，脚本验证固定 SHA-256。

默认实验使用两套数据各自的完整测试集、4/8/16-shot 和五个支持集种子。`--max-test` 只用于检查运行路径。复现 DermaMNIST-E 原生 224×224 对照时，为数据下载和实验命令加上 `--datasets derma --size 224`，并将实验输出设为 `results/derma224`。PathMNIST 也支持原生 224×224，源归档约 12.6 GB，解包缓存还需额外空间。

## 单图验收

```powershell
& $prPython -m src.predict '你的病理图像.png' --model results/full28/models/path-4shot-seed11.npz --trace
& $prPython -m src.predict '你的皮肤镜图像.png' --model results/full28/models/derma-4shot-seed11.npz --trace
```

先运行对应实验生成模型快照，再将命令中的图片路径替换为本地文件。默认输出类别编号和类别名称。加 `--trace` 可查看初判、候选类别、检索证据及是否改判。预测复用快照中的支持特征、线性权重和阈值。

## 评估协议

- PathMNIST 保留官方测试集，少样本单位为组织切块。DermaMNIST-E 使用修订版划分，通过官方 HAM10000 元数据限制每个训练病灶只进入支持集一次。
- 每个种子只从训练分区选当轮每类 K 张。同种子的小预算支持集包含在大预算支持集中。所用支持集索引及采样单位保存在 `*-supports.json`。
- 路由阈值与改判阈值在当轮支持集内做留一验证。留一图片不会进入自己的检索库。代码在完成各轮拟合及预测后才读取该数据集的测试标签。
- 同一轮比较冻结 ResNet-18 线性探针、冻结 BiomedCLIP 线性探针、最近类原型、余弦 5-NN、岭分类、线性 SVM、固定 Tip-Adapter、单视图 Tip-Adapter-F 和固定轮数的 LP++。另报零样本 BiomedCLIP。Tip-Adapter 系列使用统一固定参数，LP++ 固定跑 300 轮并使用末轮权重。CLIP-SVD、BiomedCoOp 等论文基线使用同协议适配评估，已完成的预算和种子数见基线汇总。 [LP++ 论文及实现](https://openaccess.thecvf.com/content/CVPR2024/html/Huang_LP_A_Surprisingly_Strong_Linear_Probe_for_Few-Shot_CLIP_CVPR_2024_paper.html) · [论文基线汇总](baseline/results/comparison.md)
- 全局与成对 Agent 使用同一批触发样本，各请求 4 张近邻。全量检索和调用次数匹配的随机路由用作消融。批量路由计时衡量已有特征上的边际开销。单图入口另提供一次完整图像处理的计时。

## 验收文件

每个实验目录含 `report.md`、`summary.csv`、`episodes.csv`、`routing.csv`、逐类召回率和混淆矩阵。`summary.csv` 给出跨支持集种子的均值以及对照的 Macro-F1 配对差值和 95% t 区间。`routing.csv` 记录初判出错、前两类内可改判及实际触发的样本数。逐样本预测与单图推理快照分别存于 `predictions`、`models`。`latency.csv` 由 `src.benchmark_latency` 生成，包含热机后逐图预处理、编码、分类及路由的平均延迟和 P95，源图片预先读入内存。
