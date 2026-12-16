"""Discussion figure of task 2 (species adaption) for the final talk of 2026-12-11: how much
too much each method paints, for the three training sets of the ablation.

    cd <repo root> && python <this file> <repo root> <output dir>

One chart with one message, in the grammar of the two result figures
(make_task2_results_ppt.py): the reference is ONE vertical line (predicted area = true
area), every method is a dot, and the stem between them is the excess.

  x      predicted area of the new species / its true area, log scale. It equals
         recall / precision, so it is read from the table of the results.
  rows   the three training sets, each with what its tiles hold; per set fine-tuning and
         the PlantCLEF head
  dots   small: the 12 cells (species x flight), mean of the 3 draws; large, with its
         number: the median of the cells. The median, not the mean of species of the
         tables: the mean with 10 tiles (7.5x and 16.7x) is mostly B. davidii (28x, 62x).

What it shows: with the 10 tiles alone both methods paint several times the true area, the
head more than fine-tuning (in 10 of 12 cells); the background and known-species tiles bring
both down to the same level. It replaces task2_discussion_seen_vs_precision_ppt, whose
table ("seen before the 10 tiles?") did not fit its chart: fine-tuning had "seen" the
background and gains as much from the extra tiles as the head.

All numbers are read from docs/plantclef2024_fewshot_results/task2_a2_pc24_cells_2026-12-07.csv
(12 cells x 3 draws x 8 columns, written by scripts/task2_a2_plantclef.py; it already holds
the A1 scores of the teammates' queue). No GPU, no data files. One cell x draw of fine-tuning
("+ Bg & known", S. inaequidens, draw 2) predicts no pixel of the species: its ratio is 0.
Colours as in the flow charts: fine-tuning (MiT-b2) blue, PlantCLEF orange.
"""
import itertools
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO, OUT = sys.argv[1], sys.argv[2]
CSV = f"{REPO}/docs/plantclef2024_fewshot_results/task2_a2_pc24_cells_2026-12-07.csv"
NAME = "task2_discussion_overprediction_ppt"

W, H = 12.8, 5.5           # inches, as the flow charts
DPI = 300

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e1"
B2 = "#2a78d6"             # fine-tuning of the MiT-b2 five-species model
PC = "#eb6834"             # PlantCLEF head

FS = 16                    # row labels, as in the result figures
FS_AX = 13.5               # axis

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "svg.fonttype": "path"})
B = dict(fontweight="bold")

# %% data -------------------------------------------------------------------------
# the training sets (column of the tables, row label, what the tiles hold)
SETS = [("k10", "10 tiles", "every tile holds the new species"),
        ("bg", "+ Background", "+ 200 tiles without any neophyte"),
        ("bgknown", "+ Bg & known", "+ 200–250 tiles of the 5 known species")]
METHODS = [("A1", "Fine-tuning", B2), ("A2", "PlantCLEF head", PC)]
df = pd.read_csv(CSV)
assert len(df) == 288
cols = [f"{m} {v}" for v, _, _ in SETS for m, _, _ in METHODS]
d = df[df.column.isin(cols)].copy()
assert (d.P.fillna(1) > 0).all() and d.P.isna().sum() == 1 and (d.R[d.P.isna()] == 0).all()
# predicted / true area = recall / precision; 0 where nothing is predicted
d["ratio"] = np.where(d.P.isna(), 0.0, d.R / d.P)
CELL = d.groupby(["column", "species", "flight"]).ratio.mean().unstack("column")[cols]
assert CELL.shape == (12, 6)
MED = CELL.median()
CHECK = {"A1 k10": 3.85, "A2 k10": 6.57, "A1 bg": 2.29, "A2 bg": 2.08, "A1 bgknown": 1.60,
         "A2 bgknown": 1.42}           # the analysis of 2026-12-09, from the confusion matrices
for col, v in CHECK.items():
    assert abs(MED[col] - v) < 0.006, (col, MED[col])
    print(f"{col:11s} median {MED[col]:5.2f}x   mean of species "
          f"{CELL[col].groupby('species').mean().mean():5.2f}x   "
          f"cells {CELL[col].min():.2f} .. {CELL[col].max():.1f}")
for v, _, _ in SETS:
    print(v, "head above fine-tuning in", int((CELL[f"A2 {v}"] > CELL[f"A1 {v}"]).sum()),
          "of 12 cells")

# %% figure ------------------------------------------------------------------------
fig = plt.figure(figsize=(W, H), dpi=DPI)
c = fig.add_axes([0, 0, 1, 1])            # canvas, in inches
c.set_xlim(0, W)
c.set_ylim(0, H)
c.axis("off")
AX, AY, AW, AH = 4.30, 1.42, 8.15, 3.10   # plot area, in inches
a = fig.add_axes([AX / W, AY / H, AW / W, AH / H])
for s in ("top", "right", "left"):
    a.spines[s].set_visible(False)
XLIM = (0.62, 170)
TICKS = [1, 2, 5, 10, 20, 50, 100]
a.set_xscale("log")
a.set_xlim(*XLIM)
a.set_xticks(TICKS)
a.set_xticklabels([f"{t}×" for t in TICKS])
a.minorticks_off()
a.tick_params(axis="x", labelsize=FS_AX, length=4)
a.set_yticks([])
a.set_xlabel("Predicted area of the new species ÷ its true area", fontsize=FS_AX,
             labelpad=8)
for t in TICKS[1:]:
    a.axvline(t, color=GRID, lw=1.0, zorder=1)
# rows: per training set fine-tuning above, the head below
ROW = {(g, j): 3.0 * (len(SETS) - 1 - g) + (1.95 if j == 0 else 1.05)
       for g in range(len(SETS)) for j in range(2)}
YLIM = (0.35, 8.65)
a.set_ylim(*YLIM)
a.axvline(1, color=INK, lw=3.2, zorder=6)                 # predicted = true area


def y_in(y):
    """Inches on the canvas of a row of the plot."""
    return AY + (y - YLIM[0]) / (YLIM[1] - YLIM[0]) * AH


halo = [pe.withStroke(linewidth=3, foreground="white")]
for g, (v, label, holds) in enumerate(SETS):
    for j, (key, name, color) in enumerate(METHODS):
        y, col = ROW[g, j], f"{key} {v}"
        a.plot(CELL[col].values, [y] * 12, ls="none", marker="o", ms=4.6, color=color,
               alpha=0.5, mew=0, zorder=3)
        a.plot([1, MED[col]], [y, y], color=color, lw=3.2, alpha=0.4, zorder=2,
               solid_capstyle="butt")
        a.plot([MED[col]], [y], ls="none", marker="o", ms=13, color=color, mec="white",
               mew=1.8, zorder=5)
        a.text(MED[col], y + (0.42 if j == 0 else -0.44), f"{MED[col]:.1f}×",
               ha="center", va="center", fontsize=FS_AX, color=INK, zorder=7,
               path_effects=halo, **B)
    c.text(0.35, y_in(ROW[g, 0]), label, ha="left", va="center", fontsize=FS, **B)
    c.text(0.35, y_in(ROW[g, 1]), holds, ha="left", va="center", fontsize=11, color=INK2)
    if g:
        a.axhline(ROW[g, 0] + 0.75, color=GRID, lw=1.0, zorder=1)

# # above the plot: the reference and the two methods
x1 = AX + (np.log(1) - np.log(XLIM[0])) / (np.log(XLIM[1]) - np.log(XLIM[0])) * AW
c.text(x1, AY + AH + 0.20, "Predicted = true area", ha="center", va="center", fontsize=FS_AX,
       **B)
fig.legend(handles=[Line2D([], [], ls="none", marker="o", ms=13, color=col, label=name)
                    for _, name, col in METHODS],
           loc="center right", bbox_to_anchor=((AX + AW + 0.05) / W, (AY + AH + 0.52) / H),
           ncol=2, frameon=False, fontsize=FS_AX, handletextpad=0.1, columnspacing=1.4,
           borderaxespad=0)
c.text(0.35, 0.36, "Small dots: the 12 cells (species × flight); large dot: their median.",
       ha="left", va="center", fontsize=10.5, color=INK2)
c.text(0.35, 0.14, "Recall is the same for both with 10 tiles (0.75, 0.76) and close with all "
       "tiles (0.69, 0.66).", ha="left", va="center", fontsize=10.5, color=INK2)


# %% checks and save -------------------------------------------------------------------
def all_texts():
    out = []
    for ax in fig.axes:
        out += list(ax.texts)
        if ax.axison:
            out += ax.get_xticklabels() + [ax.xaxis.label]
    for lg in fig.legends:
        out += lg.get_texts()
    return [t for t in out if t.get_visible() and t.get_text()]


def check(pad_in=0.03):
    """Fail if a text leaves the canvas or two texts overlap."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ext = [(t.get_text(), t.get_window_extent(r)) for t in all_texts()]
    problems = [f"outside canvas: {s!r}" for s, b in ext
                if b.x0 < 0 or b.y0 < 0 or b.x1 > W * DPI or b.y1 > H * DPI]
    pad = pad_in * DPI
    for (s1, b1), (s2, b2) in itertools.combinations(ext, 2):
        if (b1.x0 - pad < b2.x1 and b2.x0 - pad < b1.x1 and
                b1.y0 - pad < b2.y1 and b2.y0 - pad < b1.y1):
            problems.append(f"overlap: {s1!r} / {s2!r}")
    if problems:
        raise SystemExit(f"{NAME}: layout problems\n  " + "\n  ".join(problems))
    print(f"{NAME}: {len(ext)} texts, no overlaps")


check()
for e in ("png", "svg"):
    fig.savefig(f"{OUT}/{NAME}.{e}", dpi=DPI, facecolor="white")
plt.close(fig)
print(f"wrote {OUT}/{NAME}.png and .svg  ({W * 2.54:.1f} x {H * 2.54:.1f} cm)")
