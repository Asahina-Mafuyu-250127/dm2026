# 数据挖掘导论 2026 · 程序运行说明

**代码仓库**　[https://github.com/Asahina-Mafuyu-250127/dm2026](https://github.com/Asahina-Mafuyu-250127/dm2026)

本阶段包含必做任务 1（图像无监督聚类）和任务 2（图像异常检测）。所有计算均可用 CPU 完成。课程数据、逐图标签、模型权重、组员信息和报告模板不随公开仓库发布。

## 1. 准备数据

从课程提供的数据包解压两个目录。默认布局如下，文件名和大小写请保持不变。

```text
DM_2026_Dataset/
├── Cluster/
│   ├── dataset/                    # 600 张 PNG
│   └── cluster_labels.json
├── Image_Anomaly_Detection/
│   ├── hazelnut/
│   │   ├── train/good/             # 200 张
│   │   ├── train/bad/              # 50 张
│   │   └── test/                   # 55 张
│   ├── zipper/                     # 同样的训练结构，测试 47 张
│   └── image_anomaly_labels.json
└── dm2026/                         # 本仓库
```

在上述父目录执行以下命令。已经取得源码时，直接进入仓库目录即可。

```bash
git clone https://github.com/Asahina-Mafuyu-250127/dm2026.git
cd dm2026
```

## 2. 配置环境

实测为 Windows x64、Python 3.9.7、PyTorch 2.8.0 CPU、torchvision 0.23.0、scikit-learn 1.6.1。建议使用独立环境和 64 位 Python 3.9 至 3.11。以下以 Windows PowerShell 和 Python 3.11 为例。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe -m unittest -v
```

在 Linux 上可用 `python3.11 -m venv .venv` 和 `source .venv/bin/activate`，然后执行 `python -m pip install -r requirements.txt`。仅需 CPU 时，可先用 PyTorch 的 CPU 软件源安装相同版本的 torch、torchvision。

首次运行会从 [PyTorch 官方地址](https://download.pytorch.org/models/resnet18-f37072fd.pth) 下载约 45 MiB 的 ResNet-18 权重，并校验 SHA-256。若无法联网，可提前将该文件保存到 `.cache/resnet18-f37072fd.pth`。特征缓存按图像路径及内容散列命名。建议为模型和特征预留 1 GB 空间。运行期间不会修改原始图像。

## 3. 运行与验证

下面的 `python` 指已安装依赖的解释器。Windows 未激活虚拟环境时，用 `.\.venv\Scripts\python.exe` 替换。

```bash
python run.py                         # 连续运行两项，默认读上级目录
python run.py --task 1                # 仅聚类
python run.py --task 2                # 仅异常检测
python run.py --data "../" --refresh  # 强制重新提取特征
python run.py --out results_check     # 单独保存一次复现实验
python -m unittest -v                 # 在默认输出目录检查两项结果
```

`--data` 指向同时含有 Cluster 和 Image_Anomaly_Detection 的目录。若报错提示 PNG 数量为 0，请检查是否多解压了一层目录。完整测试需先执行 `python run.py`。只有汇总 JSON 时，单元测试会跳过逐图复核。

## 4. 实验与结果

任务 1 用冻结的 ResNet-18 提取归一化整图向量，再用 K-means++ 初始化的 K-means 分成六簇。对照为平均颜色、缩略图和 Ward 层次聚类。无监督指在本数据集上拟合时不读类别标签。预训练使用过 ImageNet 标签。聚类完成后用匈牙利算法对齐类别，另报 ARI、NMI 和轮廓系数。

| 表示与算法 | ACC | ARI | NMI | 平均轮廓系数 |
| --- | ---: | ---: | ---: | ---: |
| 平均颜色 + K-means | 0.9583 | 0.9071 | 0.9307 | 0.8167 |
| 缩略图 + K-means | 1.0000 | 1.0000 | 1.0000 | 0.6772 |
| ResNet + Ward | 1.0000 | 1.0000 | 1.0000 | 0.6847 |
| ResNet + K-means | 1.0000 | 1.0000 | 1.0000 | 0.6847 |

任务 2 分产品建库。每类随机抽取 160 张正常图建立正常图块库，剩下 40 张正常和 50 张异常图用于选择平衡准确率最高的阈值。以距离最近正常图块最远的五个位置的平均距离作为异常分数，另比较整图最近邻与局部最大值。所有阈值在读入测试标签前固定。

| Top-5 主方法 | 阈值 | AUROC | AP | F1 | 误报 | 漏报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hazelnut | 0.59945 | 1.0000 | 1.0000 | 0.9655 | 0 | 1 |
| zipper | 0.31599 | 0.9583 | 0.9063 | 0.8333 | 6 | 0 |

合计 29 个真阳性、66 个真阴性，正类 F1 为 0.8923。不同平台的浮点分数可能略有变化，簇编号置换不影响评分。

## 5. 文件索引

| 路径 | 用途 |
| --- | --- |
| `features.py` | 图像读取、权重校验、整图和局部特征、缓存 |
| `run.py` | 实验入口、对照方法、校准和评估 |
| `test_experiments.py` | 验证簇号置换、训练划分、近邻距离、阈值和逐图结果 |
| `results/clustering.json` | 聚类指标、混淆矩阵、种子稳定性和各类轮廓系数分位数 |
| `results/anomaly.json` | 三种评分方式的阈值、校准与测试指标 |
| `results/clusters.csv` | 每张图的原始簇号 |
| `results/calibration.csv` | 训练集校准子集的分数和标签 |
| `results/detection.csv` | 测试分数、阈值、预测与标签，1 为异常 |
| `results/locations.csv` | 每张测试图最远的五个图块，行列编号从 0 到 19 |

CSV 为运行后生成的本地文件。方法参考 [ResNet](https://arxiv.org/abs/1512.03385)、[K-means++](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf) 和 [PatchCore](https://arxiv.org/abs/2106.08265)。本实现保留完整正常库，使用 Top-5 均值和带标签的阈值校准。
