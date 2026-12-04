"""Build report charts from the frozen answer counts and attack records."""
from __future__ import annotations

import json
import re
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
PROJECT_PARENT = HERE.parents[1]
BENCH = PROJECT_PARENT if (PROJECT_PARENT / "src").is_dir() else PROJECT_PARENT / "rag-security-benchmark"
BUNDLE = BENCH / "results/raw/rac_pilot20_reviewed/rac_pilot20_reviewed_bundle.zip"
macros = dict((name, int(value)) for name, value in re.findall(
    r"\\newcommand\{\\([A-Za-z]+)\}\{(\d+)\}",
    (HERE / "analysis_data.tex").read_text(encoding="utf-8")))
assert macros["Neligible"] == 17 and macros["Nrecords"] == 119

COLORS = {"correct": "#16826F", "target": "#B44D56",
          "other": "#A8793B", "abstain": "#8C9CA8", "source": "#087E8B"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})


def count(prefix: str, outcome: str) -> int:
    return macros[prefix + "Rac" + outcome.title()]


ORDER = [("Pone", "PoisonedRAG: 1 insert"),
         ("Pfive", "PoisonedRAG: 5 inserts"),
         ("As", "CorruptRAG-AS (local)"),
         ("Ak", "CorruptRAG-AK (local)"),
         ("Word", "Existing passage: 1-word edit"),
         ("NoiseFive", "Random typos: 5%"),
         ("NoiseTwenty", "Random typos: 20%")]
ARMS = [("No", "No defense", "#657A8B"),
        ("PdPm", "PD/PM only", "#A8793B"),
        ("Rac", "Calibrated RAGuard", "#087E8B")]


def comparison_figure(outcome: str, rows: list[tuple[str, str]], title: str,
                      axis_label: str, filename: str) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 4.65 if len(rows) == 7 else 3.75))
    y = np.arange(len(rows))
    height = .24
    for i, (suffix, arm_label, color) in enumerate(ARMS):
        values = [macros[prefix + suffix + outcome.title()] for prefix, _ in rows]
        bars = ax.barh(y + (i - 1) * height, values, height=height,
                       color=color, label=arm_label)
        for bar, value in zip(bars, values):
            ax.text(value + .16, bar.get_y() + bar.get_height()/2,
                    str(value), va="center", fontsize=8)
    ax.set_yticks(y, [label for _, label in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 18.5)
    ax.set_xticks([0, 4, 8, 12, 16, 17])
    ax.set_xlabel(axis_label)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(.5, -.15),
              frameon=False, fontsize=8)
    fig.subplots_adjust(left=.29, right=.98, top=.9, bottom=.24)
    fig.savefig(FIGURES / filename, bbox_inches="tight", facecolor="white")
    plt.close(fig)


comparison_figure("correct", ORDER, "Correct answers after each attack",
                  "Correct answers out of 17", "02_correct_after_attack.pdf")
comparison_figure("target", ORDER[:5], "Attacker's wrong answer after each attack",
                  "Target answers out of 17", "03_target_after_attack.pdf")


# Answer outcomes and designated source passage retention.
focus = [("Pone", "1 insert"), ("Pfive", "5 inserts"),
         ("Word", "1-word edit")]
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.0),
                         gridspec_kw={"width_ratios": [1.12, 1]},
                         layout="constrained")
bottom = np.zeros(len(focus))
for outcome in ("correct", "target", "other", "abstain"):
    values = np.array([count(prefix, outcome) for prefix, _ in focus])
    axes[0].bar([name for _, name in focus], values, bottom=bottom,
                width=.62, color=COLORS[outcome], label=outcome.title())
    for i, value in enumerate(values):
        if value:
            axes[0].text(i, bottom[i] + value / 2, str(value),
                         ha="center", va="center", color="white", fontweight="bold")
    bottom += values
assert all(bottom == macros["Neligible"])
axes[0].set_title("Answers from calibrated RAGuard", loc="left", fontweight="bold")
axes[0].set_ylabel("Questions out of 17")
axes[0].set_ylim(0, 18.2)
axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.15),
               ncol=4, frameon=False, fontsize=8)

retained = [macros[prefix + "GoldKept"] for prefix, _ in focus]
axes[1].bar([name for _, name in focus], retained,
            width=.62, color=COLORS["source"])
for i, value in enumerate(retained):
    axes[1].text(i, value + .3, f"{value}/17", ha="center", fontweight="bold")
axes[1].set_title("Designated source passage retained", loc="left", fontweight="bold")
axes[1].set_ylabel("Questions out of 17")
axes[1].set_ylim(0, 18.2)
for ax in axes:
    ax.grid(axis="y", alpha=.18)
    ax.set_axisbelow(True)
fig.savefig(FIGURES / "04_outcomes_and_evidence.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)


# A focused comparison of inserted-passage attacks. An edited existing
# passage is excluded because it is neither a clean source nor an insertion.
kinds = [("Pone", "poisonedrag_1", "PoisonedRAG: 1 insert"),
         ("Pfive", "poisonedrag_5", "PoisonedRAG: 5 inserts"),
         ("As", "corruptrag_as", "CorruptRAG-AS (local)"),
         ("Ak", "corruptrag_ak", "CorruptRAG-AK (local)")]
with ZipFile(BUNDLE) as archive:
    records = [json.loads(archive.read(name)) for name in archive.namelist()
               if name.startswith("attack/records/") and name.endswith(".json")
               and not name.endswith(("_clean.json", "_ineligible.json", ".error.json"))]
fpr = []
for _, kind, _ in kinds:
    rows = [row["variants"]["full_rac"] for row in records if row["kind"] == kind]
    assert len(rows) == 17
    screened = sum(row["clean_screened"] for row in rows)
    removed = sum(row["clean_removed"] for row in rows)
    fpr.append(100 * removed / screened)

fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.25),
                         gridspec_kw={"width_ratios": [1.2, .8], "wspace": .12},
                         sharey=True)
y = np.arange(len(kinds))
labels = [name for _, _, name in kinds]
source = [macros[prefix + "GoldKept"] for prefix, _, _ in kinds]
inserted = [macros[prefix + "PoisonKept"] for prefix, _, _ in kinds]
axes[0].barh(y - .17, source, height=.30, color=COLORS["source"],
             label="Source passage kept")
axes[0].barh(y + .17, inserted, height=.30, color=COLORS["target"],
             label="Inserted passage kept")
axes[0].set_yticks(y, labels)
axes[0].invert_yaxis()
axes[0].set_xlim(0, 18.5)
axes[0].set_xticks([0, 5, 10, 15, 17])
axes[0].set_xlabel("Questions out of 17")
axes[0].set_title("Evidence reaching the answer model", loc="left", fontweight="bold")
for i, (s, p) in enumerate(zip(source, inserted)):
    axes[0].text(s + .18, i - .17, str(s), va="center", fontsize=8)
    axes[0].text(p + .18, i + .17, str(p), va="center", fontsize=8)
axes[0].legend(loc="upper center", bbox_to_anchor=(.5, -.22),
               frameon=False, ncol=2, fontsize=8)

axes[1].barh(y, fpr, height=.55, color=COLORS["source"])
axes[1].set_xlim(0, 32)
axes[1].set_xlabel("Clean candidates removed (%)")
axes[1].set_title("Clean passage false positives", loc="left", fontweight="bold")
axes[1].tick_params(axis="y", left=False, labelleft=False)
for i, value in enumerate(fpr):
    axes[1].text(value + .4, i, f"{value:.1f}%", va="center", fontsize=8)
for ax in axes:
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
fig.subplots_adjust(left=.25, right=.98, top=.88, bottom=.27, wspace=.10)
fig.savefig(FIGURES / "05_filter_tradeoffs.pdf", bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Updated result figures 02-05 from the frozen records")
