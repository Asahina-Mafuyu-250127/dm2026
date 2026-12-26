# 数据挖掘导论课程报告

[六页完整报告](course-report.pdf) · [运行与复现说明](../README.md)

本目录包含四个必做任务的完整正文、实验结果和图表，不含学生身份信息。PDF 采用独立双栏排版，LaTeX 使用课程模板，分页和章节编号可随编译环境变化。

## 使用课程模板编译

1. 在[课程云盘](https://bhpan.buaa.edu.cn/link/AA29E06E1DF21C419D9A1F56FFB409B665)取得 `course-report-template.zip` 并导入 Overleaf。
2. 保留模板的 `latexmkrc`、`styles/` 和 `fonts/`。将本目录的 `course-report.tex`、四个任务的 tex 文件与整个 `figures/` 目录放到项目根目录，替换模板原来的主文件。
3. 选择 pdfLaTeX，主文件为 `course-report.tex`。正文中引用的四幅图均提供矢量 PDF。

## 数据与结果

在仓库根目录执行 `python -m pip install -r requirements.txt`，再执行 `python report/plot.py`，即可从仓库保存的结果重绘四幅图。脚本在 `report/figures/` 下同时生成 PDF 和 PNG；编译报告只需 PDF。

- [图像聚类](../task1/results/clustering.json)：用各类轮廓系数的五数概括绘制图 1。
- [图像异常检测](../task2/results/anomaly.json)：图 2 使用三种方法在两个测试集上的精确率和召回率。
- [单步预测](../task3/results/predictions.csv)：图 3 选取 2020 年 5 月 26 日的连续 144 条预测。
- [甲状腺异常检测](../task4/results/predictions.csv)：图 4 使用独立测试集的两种异常分数和真实标签。
