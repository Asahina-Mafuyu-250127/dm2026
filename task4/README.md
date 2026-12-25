# 任务 4 · 正常样本训练的甲状腺异常检测

在本目录用 Python 3.11 或 3.12 运行：

```sh
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
```

默认输入 data/thyroid/ 下的 train-set.csv 和 test-set.csv，来自课程 thyroid.zip。可加 `--data path/to/thyroid --out results`。训练集仅含 6 个特征；测试集最后一列 label 只参与评估。

种子 2026，1471 条参考样本拟合中位数和四分位距，368 条正常样本用于独立校准。分数为最近 10 个参考点的平均欧氏距离，对照为标准化后到中心的距离。主误报目标 5%，严格超过校准分数升序第 351 项才判异常。

results/thyroid.json 保存训练统计、ROC-AUC、AP 和四档阈值的指标。results/calibration.csv 记录校准样本行号及两种分数。results/predictions.csv 记录测试行号、标签、两种分数及各自 5% 档预测；行号均从 1 开始，不含表头。主模型 AUC 0.9787，AP 0.8191，TP/FP/FN/TN 为 88/93/6/1746。
