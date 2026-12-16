# 任务 1 · 图像无监督聚类

**代码仓库**　[https://github.com/Asahina-Mafuyu-250127/dm2026](https://github.com/Asahina-Mafuyu-250127/dm2026)

本目录已包含完整课程数据，可单独复制和运行。请在 `task1` 目录执行下面的命令。

## 随仓库提供的数据

```text
data/Cluster/
├── dataset/              # 600 张 PNG
└── cluster_labels.json
```

默认读取 `data/Cluster/`，路径相对于本任务的 `run.py`。直接运行即可。`--data` 只用于指定其他副本。请保留 [数据来源和许可](data/README.md) 与 [文件校验清单](data/SHA256SUMS)。

## 环境和运行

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

在已安装依赖的 Python 环境下也可直接执行以下命令。先运行实验再测试，缺少逐图 CSV 时集成测试会跳过。

```bash
python run.py
python -m unittest -v
```

自定义数据路径时，用实际目录替换下面的示例。加 `--refresh` 可重新提取特征，`--out` 可另存一份结果。测试默认核对本目录的 `results/`。

```bash
python run.py --data "D:/DM_2026_Dataset/Cluster" --refresh --out results_check
```

## 实验结果

任务 1 用冻结的 ResNet-18 提取归一化整图向量，再用 K-means++ 初始化的 K-means 分成六簇。对照为平均颜色、缩略图和 Ward 层次聚类。无监督指在本数据集上拟合时不读类别标签。预训练使用过 ImageNet 标签。聚类完成后用匈牙利算法对齐类别，另报 ARI、NMI 和轮廓系数。

| 表示与算法 | ACC | ARI | NMI | 平均轮廓系数 |
| --- | ---: | ---: | ---: | ---: |
| 平均颜色 + K-means | 0.9583 | 0.9071 | 0.9307 | 0.8167 |
| 缩略图 + K-means | 1.0000 | 1.0000 | 1.0000 | 0.6772 |
| ResNet + Ward | 1.0000 | 1.0000 | 1.0000 | 0.6847 |
| ResNet + K-means | 1.0000 | 1.0000 | 1.0000 | 0.6847 |

## 本目录文件

| 路径 | 用途 |
| --- | --- |
| `run.py` | 图像无监督聚类的运行入口及评估 |
| `features.py` | 图像处理、权重校验与特征缓存 |
| `requirements.txt` | Python 依赖 |
| `test_experiments.py` | 本任务的单元测试与结果核对 |
| `results/clustering.json` | 聚类指标、混淆矩阵、种子稳定性和各类轮廓系数分位数 |
| `results/clusters.csv` | 每张图的原始簇号 |

公开仓库包含数据集和汇总 JSON。逐图 CSV 由本任务运行生成，组内交接包中已附上。方法参考 [ResNet](https://arxiv.org/abs/1512.03385) 和 [K-means++](https://theory.stanford.edu/~sergei/papers/kMeansPP-soda.pdf)。
