# 数据挖掘导论 2026 · 任务 3 和 4

配套仓库：https://github.com/Asahina-Mafuyu-250127/dm2026

在仓库根目录运行 `verify34.py` 可复现以下两个实验。任务 1、2 仍使用 `verify.py`。另见[报告 PDF](report34/Tasks34.pdf)和[LaTeX 章节及绘图说明](report34/)。

| 任务 | 独立运行说明 | 仓库内数据 | 汇总结果 |
|---|---|---|---|
| 3 · 时间序列预测 | [task3](task3/README.md) | [天气](task3/data/weather.csv) | [forecast.json](task3/results/forecast.json) |
| 4 · 无监督疾病判断 | [task4](task4/README.md) | [甲状腺](task4/data/thyroid/) | [thyroid.json](task4/results/thyroid.json) |

推荐 Python 3.11，兼容原项目 NumPy 1.26.4 和 scikit-learn 1.6.1 的版本约束。本次实测 Windows CPU、Python 3.12、NumPy 2.3.5、scikit-learn 1.7.2、SciPy 1.16.3。无需下载权重。

```sh
python -m pip install -r requirements34.txt
python verify34.py --data-only
python verify34.py
```

只检查一项可执行 `python verify34.py --task task3` 或 `python verify34.py --task task4`。从任意位置按脚本路径启动均可，默认重写对应 results 文件。测试范围涵盖时间缺口、无效目标、未来信息隔离、查询集独立性、距离及阈值计算。

数据来源：[课程云盘](https://bhpan.buaa.edu.cn/link/AA29E06E1DF21C419D9A1F56FFB409B665)，保留原 CSV 的字节与次序。SHA-256 清单见 verify34.py。课程说明见作业说明第 4、5 页。
