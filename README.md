# 数据挖掘导论 2026 · 程序运行说明

**代码仓库**　[https://github.com/Asahina-Mafuyu-250127/dm2026](https://github.com/Asahina-Mafuyu-250127/dm2026)

两个任务均已附原始 PNG 和标签 JSON，共约 1.04 GiB。普通 Git 克隆即可，无需 Git LFS、课程网盘或手动解压。程序按脚本所在目录定位数据，不依赖原电脑的路径。两个任务可分别运行，均支持 CPU。

| 任务 | 独立运行说明 | 仓库内数据 | 汇总结果 |
| --- | --- | --- | --- |
| 1 · 图像无监督聚类 | [task1](task1/README.md) | [600 张图与标签](task1/data/Cluster/) | [clustering.json](task1/results/clustering.json) |
| 2 · 图像异常检测 | [task2](task2/README.md) | [602 张图与标签](task2/data/Image_Anomaly_Detection/) | [anomaly.json](task2/results/anomaly.json) |

## 从一台新电脑开始

准备 Git 和 64 位 Python 3.9 至 3.11。下面以 Python 3.11 为例。首次安装依赖、下载预训练权重需要联网。每个任务首次提取特征时自动从 [PyTorch](https://download.pytorch.org/models/resnet18-f37072fd.pth) 下载约 45 MiB 的 ResNet-18 权重并校验，之后使用本地缓存。

### Windows PowerShell

```powershell
git clone --depth 1 https://github.com/Asahina-Mafuyu-250127/dm2026.git
cd dm2026
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe verify.py
```

已安装其他受支持版本时，请把 `py -3.11` 改成对应版本的 Python 命令。上述方式无需激活虚拟环境。

### Linux 或 macOS

```bash
git clone --depth 1 https://github.com/Asahina-Mafuyu-250127/dm2026.git
cd dm2026
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python verify.py
```

## 如何检查

`verify.py` 先根据课程原文件的 SHA-256 清单校验数据，再分别启动各目录的 `run.py` 和单元测试。首次运行从图像提取特征。重复运行会复用各目录 `.cache/` 中的特征，但会重新拟合和评估。以下示例的 `python` 指虚拟环境解释器。

| 需要做什么 | 在仓库根目录执行 |
| --- | --- |
| 只校验数据，无需第三方依赖 | `python verify.py --data-only` |
| 仅运行和检查任务 1 | `python verify.py --task task1` |
| 仅运行和检查任务 2 | `python verify.py --task task2` |
| 从原图重算聚类 | `python task1/run.py --refresh` |
| 从原图重算异常检测 | `python task2/run.py --refresh` |

也可以只进入 `task1` 或 `task2`，安装该文件夹下的 `requirements.txt` 并执行 `python run.py`。默认路径分别是 `task1/data/Cluster/` 和 `task2/data/Image_Anomaly_Detection/`。使用外部副本时可给相应的 `run.py` 加 `--data`。

## 结果核对

- **任务 1** 在 `task1/results/` 生成指标和 600 张图的原始簇号。ResNet-18 + K-means 的 ACC、ARI、NMI 均为 1.0000，平均轮廓系数为 0.6847。
- **任务 2** 在 `task2/results/` 生成检测指标、阈值校准记录、逐图预测和图块位置。Top-5 方法的榛子 F1 为 0.9655，拉链 F1 为 0.8333，合计 6 个误报和 1 个漏报。

完整运行会分别显示 3 项聚类测试和 4 项检测测试的结果。不同平台的浮点数末位可能略有差异。仓库保留汇总 JSON，逐图 CSV 由程序生成。

## 数据来源

课程使用 [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) 的图像子集，按课程任务重新组织文件和划分。图像遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，仅供非商业使用。详见[聚类数据说明](task1/data/README.md)和[异常检测数据说明](task2/data/README.md)。
