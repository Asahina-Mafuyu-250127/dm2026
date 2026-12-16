# 任务 2 · 图像异常检测

**代码仓库**　[https://github.com/Asahina-Mafuyu-250127/dm2026](https://github.com/Asahina-Mafuyu-250127/dm2026)

本目录已包含完整课程数据，可单独复制和运行。请在 `task2` 目录执行下面的命令。

## 随仓库提供的数据

```text
data/Image_Anomaly_Detection/
├── hazelnut/
│   ├── train/good/       # 200 张
│   ├── train/bad/        # 50 张
│   └── test/             # 55 张
├── zipper/               # 训练结构相同，测试 47 张
└── image_anomaly_labels.json
```

默认读取 `data/Image_Anomaly_Detection/`，路径相对于本任务的 `run.py`。直接运行即可。`--data` 只用于指定其他副本。请保留 [数据来源和许可](data/README.md) 与 [文件校验清单](data/SHA256SUMS)。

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
python run.py --data "D:/DM_2026_Dataset/Image_Anomaly_Detection" --refresh --out results_check
```

## 实验结果

任务 2 分产品建库。每类随机抽取 160 张正常图建立正常图块库，剩下 40 张正常和 50 张异常图用于选择平衡准确率最高的阈值。以距离最近正常图块最远的五个位置的平均距离作为异常分数，另比较整图最近邻与局部最大值。所有阈值在读入测试标签前固定。

| Top-5 主方法 | 阈值 | AUROC | AP | F1 | 误报 | 漏报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| hazelnut | 0.59945 | 1.0000 | 1.0000 | 0.9655 | 0 | 1 |
| zipper | 0.31599 | 0.9583 | 0.9063 | 0.8333 | 6 | 0 |

合计 29 个真阳性、66 个真阴性，正类 F1 为 0.8923。不同平台的浮点分数可能略有变化。

## 本目录文件

| 路径 | 用途 |
| --- | --- |
| `run.py` | 图像异常检测的运行入口及评估 |
| `features.py` | 图像处理、权重校验与特征缓存 |
| `requirements.txt` | Python 依赖 |
| `test_experiments.py` | 本任务的单元测试与结果核对 |
| `results/anomaly.json` | 三种评分方式的阈值、校准与测试指标 |
| `results/calibration.csv` | 训练集校准子集的分数和标签 |
| `results/detection.csv` | 测试分数、阈值、预测与标签，1 为异常 |
| `results/locations.csv` | 每张测试图最远的五个图块，行列编号从 0 到 19 |

公开仓库包含数据集和汇总 JSON。逐图 CSV 由本任务运行生成，组内交接包中已附上。方法参考 [ResNet](https://arxiv.org/abs/1512.03385) 和 [PatchCore](https://arxiv.org/abs/2106.08265)。
