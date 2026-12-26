# 数据挖掘导论 2026 · 四项必做任务

[代码仓库](https://github.com/Asahina-Mafuyu-250127/dm2026) · [完整报告 PDF](report/course-report.pdf) · [LaTeX 正文及编译说明](report/) · [任务 3、4 专项说明](README34.md)

四个实验均支持 CPU。各自的输入数据、运行入口、测试和结果都在对应目录内。**运行全部任务需依次执行 `verify.py` 和 `verify34.py`**，前者负责图像，后者负责天气和甲状腺数据。

| 任务与独立说明 | 输入 | 方法 | 结果 |
|---|---|---|---|
| [1 · 图像无监督聚类](task1/README.md) | [600 张图，6 类](task1/data/Cluster/) | ResNet-18 全局特征与 K-means | [clustering.json](task1/results/clustering.json) |
| [2 · 图像异常检测](task2/README.md) | [榛子和拉链，共 602 张](task2/data/Image_Anomaly_Detection/) | 正常图块近邻距离与 Top-5 聚合 | [anomaly.json](task2/results/anomaly.json) |
| [3 · 时间序列预测](task3/README.md) | [26,200 条气象记录](task3/data/weather.csv) | 12 步窗口与增量岭回归 | [forecast.json](task3/results/forecast.json) |
| [4 · 无监督疾病判断](task4/README.md) | [3,772 条脱敏记录](task4/data/thyroid/) | 正常样本校准的 10 近邻距离 | [thyroid.json](task4/results/thyroid.json) |

## 环境与运行

建议统一使用 **64 位 Python 3.11** 和 Git。仓库含约 1.04 GiB 的图像与标签，普通 Git 克隆即可，无需 Git LFS 或手动解压。首次安装依赖需要联网；任务 1、2 各自在首次提取特征时从 [PyTorch](https://download.pytorch.org/models/resnet18-f37072fd.pth) 下载并校验约 45 MiB 的权重，之后复用本地缓存。任务 3、4 不需要预训练权重。

### Windows PowerShell

```powershell
git clone --depth 1 https://github.com/Asahina-Mafuyu-250127/dm2026.git
cd dm2026
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements34.txt
.\.venv\Scripts\python.exe verify.py
.\.venv\Scripts\python.exe verify34.py
```

### Linux 或 macOS

```bash
git clone --depth 1 https://github.com/Asahina-Mafuyu-250127/dm2026.git
cd dm2026
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements34.txt
python verify.py
python verify34.py
```

## 按需检查

以下命令在仓库根目录执行，`python` 指虚拟环境解释器。两套验证入口先按 SHA-256 清单检查原始数据，再运行对应实验和单元测试。仅校验数据时不需要第三方库。

| 目的 | 命令 |
|---|---|
| 仅校验四项数据 | 分别运行 `python verify.py --data-only`、`python verify34.py --data-only` |
| 聚类 | `python verify.py --task task1` |
| 图像异常检测 | `python verify.py --task task2` |
| 天气预测 | `python verify34.py --task task3` |
| 甲状腺异常检测 | `python verify34.py --task task4` |
| 重新提取图像特征 | `python task1/run.py --refresh` 或 `python task2/run.py --refresh` |

单独运行时，也可进入任一任务目录，执行 `python -m pip install -r requirements.txt` 和 `python run.py`。程序按脚本位置定位默认数据；`--data` 接受任务 1、2 的数据目录、任务 3 的 CSV 文件或任务 4 的 thyroid 目录。默认写入各自的 `results/`；保留原结果可指定 `--out`。

## 结果核对

| 任务 | 主方法结果 | 明细输出 |
|---|---|---|
| 1 | ACC、ARI、NMI 均为 1.0000，平均轮廓系数 0.6847 | 原始簇号 clusters.csv |
| 2 | 榛子 F1 0.9655，拉链 F1 0.8333；共 6 个误报、1 个漏报 | detection.csv、calibration.csv、locations.csv |
| 3 | 5,177 个测试窗口；MAE 1.8275 ppm，RMSE 3.2643 ppm，R² 0.9793 | [逐点预测](task3/results/predictions.csv) |
| 4 | 5% 校准目标下检出 88/94 例；ROC-AUC 0.9787，AP 0.8191，F1 0.6400 | [预测](task4/results/predictions.csv)、[校准分数](task4/results/calibration.csv) |

任务 1、2 的逐图 CSV 在本地运行时生成。图像特征保存在各自的 `.cache/`，再次运行仍会重新拟合和评估。四项任务依次包含 3、4、2、3 项测试。不同平台的浮点数末位可能略有差异。

## 数据来源

[课程云盘](https://bhpan.buaa.edu.cn/link/AA29E06E1DF21C419D9A1F56FFB409B665)提供四项数据、作业说明和 LaTeX 模板。图像为按课程任务重新组织的 [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) 子集，遵循 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，仅供非商业使用。详见[聚类数据说明](task1/data/README.md)和[异常检测数据说明](task2/data/README.md)。
