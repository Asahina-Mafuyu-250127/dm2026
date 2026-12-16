# 数据挖掘导论 2026 · 程序运行说明

**代码仓库**　[https://github.com/Asahina-Mafuyu-250127/dm2026](https://github.com/Asahina-Mafuyu-250127/dm2026)

两个任务独立运行。每个文件夹都有自己的入口、特征提取、依赖、测试、说明和结果目录。只运行其中一项时，只需准备对应的课程数据集。两项均支持 CPU。

| 任务 | 运行说明 | 代码入口 | 结果 | 实测指标 |
| --- | --- | --- | --- | --- |
| 1 · 图像无监督聚类 | [task1](task1/README.md) | [run.py](task1/run.py) | [聚类结果](task1/results/clustering.json) | ACC、ARI、NMI 均为 1.0000 |
| 2 · 图像异常检测 | [task2](task2/README.md) | [run.py](task2/run.py) | [检测结果](task2/results/anomaly.json) | 榛子 F1 0.9655，拉链 F1 0.8333 |

## 准备目录

```text
DM_2026_Dataset/
├── Cluster/                   # 仅任务 1 需要
├── Image_Anomaly_Detection/   # 仅任务 2 需要
└── dm2026/                    # 本仓库
    ├── task1/
    │   ├── run.py
    │   ├── features.py
    │   ├── requirements.txt
    │   ├── test_experiments.py
    │   ├── README.md
    │   └── results/
    └── task2/                 # 同样的结构，内容独立
```

在数据集父目录执行 `git clone https://github.com/Asahina-Mafuyu-250127/dm2026.git`。已有源码时可跳过克隆。以下命令均从仓库根目录 `dm2026` 开始，任选一组。建议使用 Python 3.9 至 3.11 的独立环境，Windows PowerShell 和 Linux 的配置细节见各任务 README。

## 任务 1 · 图像无监督聚类

```bash
cd task1
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
```

结果在 `task1/results/`，包括聚类指标与 600 张图片的簇号。

## 任务 2 · 图像异常检测

```bash
cd task2
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
```

结果在 `task2/results/`，包括检测指标、阈值校准分数、逐图预测和高分图块位置。

若数据不在默认路径，给对应的 `run.py` 添加 `--data` 参数，指定该数据集路径或其父目录。首次运行会下载 ResNet-18 权重，离线准备方法见各任务说明。每个任务单独维护 `.cache/`。公开仓库只提供代码、说明与汇总 JSON，逐图 CSV 在本地生成。
