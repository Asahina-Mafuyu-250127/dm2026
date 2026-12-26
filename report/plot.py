from pathlib import Path
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from sklearn.metrics import precision_recall_curve

base = Path(__file__).resolve().parent
figdir = base / "figures"
figdir.mkdir(exist_ok=True)
font = base / "fonts/times.ttf"
if font.exists():
    font_manager.fontManager.addfont(str(font))
plt.rcParams.update({"font.family":["Times New Roman", "DejaVu Serif"], "font.size":8,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "pdf.fonttype":42, "axes.linewidth":.6, "legend.frameon":False})


def rows(task):
    with (base.parent / f"task{task}/results/predictions.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.tight_layout(pad=.3)
    fig.savefig(figdir / (name + ".pdf"))
    fig.savefig(figdir / (name + ".png"), dpi=350)
    plt.close(fig)


def finish(name, xlabel, ylabel):
    ax.set(xlabel=xlabel, ylabel=ylabel)
    ax.grid(axis="y", color="#dae1e8", linewidth=.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2)
    save(fig, name)


data = json.loads((base.parent / "task1/results/clustering.json").read_text(encoding="utf-8"))
fig,ax=plt.subplots(figsize=(3.5,1.73))
for i,(k,(a,b,m,d,e)) in enumerate(data["silhouette_by_class"].items()):
    ax.hlines(i,a,e,color="#284a62")
    ax.hlines(i,b,d,color="#2a798d",lw=4)
    ax.scatter(m,i,s=11,color="#b74816",zorder=4)
    ax.text(.862,i,f"{m:.3f}",va='center')
ax.set(yticks=range(6),yticklabels=data['classes'],xlim=(.4,.93),ylim=(5.5,-.55),xlabel='Silhouette coefficient',xticks=np.arange(.4,.91,.1))
ax.grid(axis='x',alpha=.22)
save(fig,"cluster")

dd = json.loads((base.parent / "task2/results/anomaly.json").read_text(encoding="utf-8"))
fig,ax=plt.subplots(figsize=(3.5,1.73))
for metric,offset,color in [('precision',-.18,'#204662'),('recall',.18,'#d47834')]:
    ax.bar(np.arange(6)+offset,[v["test"][metric] for g in dd.values() for v in g.values()],width=.33,label=metric.capitalize(),color=color)
ax.set(xticks=np.arange(6),xticklabels=['Global','Max','Top-5']*2,ylim=(0,1.02),yticks=[0,.25,.5,.75,1])
ax.axvline(2.5,lw=.55,color='gray')
ax.set_xlabel('Hazelnut                       Zipper')
ax.legend(loc='lower center',bbox_to_anchor=(.5,.99),ncol=2,frameon=False,borderaxespad=0)
save(fig,'detect')



d = [r for r in rows(3) if r["target_time"].startswith("2020-05-26")]
assert len(d) == 144
fig, ax = plt.subplots(figsize=(3.5,1.73))
for key, label, color, ls in [("actual","Observed","#133b59","-"),
                              ("all","Forecast","#cf541d","--")]:
    ax.plot(np.arange(144)/6, [float(r[key]) for r in d], color=color,
            lw=.95, label=label, ls=ls)
ax.set(xlim=(0,24), xticks=range(0,25,4))
ax.legend(loc="best", ncol=2)
finish("weather", "Hour of day", "CO$_2$ (ppm)")

d = rows(4)
y = [int(r["label"]) for r in d]
fig, ax = plt.subplots(figsize=(3.5,1.73))
for key, label, color, ls in [("standard_l2","Center","#cf541d","--"),
                              ("robust_knn","10-NN","#133b59","-")]:
    p, r, _ = precision_recall_curve(y, [float(row[key]) for row in d])
    ax.step(r, p, where="post", label=label, color=color, ls=ls, lw=1)
pred = np.array([int(row["prediction"]) for row in d])
tp = np.dot(y, pred)
ax.scatter(tp/sum(y), tp/pred.sum(), color="#00855e", zorder=5, s=18)
ax.set(xlim=(0,1.02), ylim=(0,1.05))
ax.legend(loc="lower left", ncol=2)
finish("thyroid", "Recall", "Precision")
