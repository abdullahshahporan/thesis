"""Create the report-only clean-utility plot from frozen pilot counts."""
from pathlib import Path
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / "figures" / "clean_utility_report.pdf"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
labels = ["No defense", "PD/PM only", "Calibrated RAGuard"]
colors = ["#657A8B", "#A47A3D", "#087E8B"]
fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), sharey=True,
                         gridspec_kw={"wspace": .13})
for ax, vals, title in zip(axes, ([17, 17, 17], [0, 0, 0]),
                            ("Correct answers on clean questions ↑",
                             "Empty final evidence sets ↓")):
    bars = ax.barh(labels, vals, color=colors, height=.55)
    ax.invert_yaxis()
    ax.set_xlim(0, 21)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_xlabel("Questions out of 20")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.grid(axis="x", color="#E8EDF0")
    ax.set_axisbelow(True)
    for bar, value in zip(bars, vals):
        ax.text(value + .25, bar.get_y() + bar.get_height()/2,
                f"{value}/20", va="center", fontsize=10, color="#23313D")
fig.suptitle("Clean utility | 20 selected questions", x=.06, y=1.01,
             ha="left", fontsize=14, fontweight="bold", color="#23313D")
fig.savefig(OUT, bbox_inches="tight", facecolor="white")
print(OUT)
