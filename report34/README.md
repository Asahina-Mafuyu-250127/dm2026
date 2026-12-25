# 任务三与任务四

[两页报告预览](Tasks34.pdf) · [实验运行说明](../README34.md)

在课程提供的 LaTeX 模板工程中加入 `task3.tex`、`task4.tex` 和 `figures34/`。将原来的两个示例章节替换为：

```tex
\input{task3}
\FloatBarrier
\input{task4}
\FloatBarrier
```

单独编译这两个章节时，在[课程云盘](https://bhpan.buaa.edu.cn/link/AA29E06E1DF21C419D9A1F56FFB409B665)下载 course-report-template.zip，解压后使用这里的 course-report.tex 作为主文件，保留原模板的字体、样式与 latexmkrc，编译器选择 pdfLaTeX。

图表已附。需要重绘时，在仓库根目录安装 requirements34.txt 和 matplotlib，再执行 `python report34/plot34.py`。有课程字体时可将 times.ttf 放在 report34/fonts/ 下。
