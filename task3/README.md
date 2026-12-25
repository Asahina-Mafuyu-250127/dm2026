# 任务 3 · 下一时刻 CO₂ 浓度预测

在本目录用 Python 3.11 或 3.12 运行：

```sh
python -m pip install -r requirements.txt
python run.py
python -m unittest -v
```

默认输入 data/weather.csv。可加 `--data path/to/weather.csv --out results`。原始文件来自课程云盘。日期列不作为特征。剔除完全重复行，把 -9999 标为无效，跳过不连续或含无效输入、无效目标的窗口。按去重后的行号切分 70%/10%/20%，目标时刻决定归属，测试时逐步使用已观测历史。

12×21 标准化读数与最近两次 21 维差分组成 294 维向量。岭回归拟合下一步增量，验证集按 RMSE 选正则系数，训练和验证合并后重新计算均值、标准差并拟合。对照为上次实测值和单变量岭回归。

results/forecast.json 记录清洗、时间边界、验证误差和各模型测试指标（变化幅度以 5 ppm 分组）。results/predictions.csv 的列依次为目标时间、实际浓度、延续预测、单变量预测、全指标预测、全指标预测增量，浓度单位 ppm。测试共 5177 条，全指标 MAE 1.8275、RMSE 3.2643、R² 0.9793。
