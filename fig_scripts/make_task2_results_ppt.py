"""Result figures of task 2 (species adaption) for the final talk of 2026-12-11.

    cd <repo root> && python <this file> <repo root> <output dir>

Both figures use the same grammar: the received model (all labels, the baseline) is ONE
vertical line, every few-shot method is a dot, and the stem between them is the gap.

  task2_result1_vs_received_ppt   per species: best variant of each method (+ Bg & known),
                                  x = F1 of the new species minus that of the received model
  task2_result2_ablation_ppt      mean of the 6 species, x = F1: the columns of the tables
                                  A1 (fine-tuning, Max's queue of 2026-12-06) and A2 (PlantCLEF)

Each figure fills a slide: same size as the flow chart (make_final_flow_ppt.py, 32.5 x 14.0 cm),
and only the text that is needed to read it. What the slide or the speaker says instead:
score = F1 of the new species on the rest of the adapted flight (unseen site); small dots =
the 3 draws of the 10 tiles; R. typhina's received model is the one of the fold that holds
the site out; received F1 per species (S. inaequidens: 0.22) is in table B.

All numbers are read from docs/plantclef2024_fewshot_results/task2_a2_pc24_cells_2026-12-07.csv
(12 cells x 3 draws x 8 columns, written by scripts/task2_a2_plantclef.py; it already holds
the A1 and received scores of the teammates' queue). No GPU, no data files.
Means as in the tables: per species over its sites, then over the 6 species, per draw;
mean and std (ddof = 1) over the 3 draws.
Colours as in the flow chart: fine-tuning (MiT-b2) blue, PlantCLEF orange.
"""
import itertools
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO, OUT = sys.argv[1], sys.argv[2]
CSV = f"{REPO}/docs/plantclef2024_fewshot_results/task2_a2_pc24_cells_2026-12-07.csv"

W, H = 12.8, 5.5           # inches, as the flow chart
DPI = 300

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e1"
RULE = "#bdbcb5"            # the line above the mean row
B2 = "#2a78d6"             # fine-tuning of the MiT-b2 five-species model
PC = "#eb6834"             # PlantCLEF head

FS = 16                    # row labels
FS_AX = 13.5               # axis

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "svg.fonttype": "path"})

# %% data -------------------------------------------------------------------------
SPECIES = ["B_davidii", "R_typhina", "S_inaequidens", "A_altissima", "R_japonica",
           "B_orientalis"]                                   # order of the tables
df = pd.read_csv(CSV)
assert len(df) == 288 and set(df.species) == set(SPECIES)
# F1 per column, species and draw (mean over the sites of the species)
sp = (df.groupby(["column", "species", "draw"]).F1.mean().unstack("draw")
        .reindex(SPECIES, level="species"))
mean_sp = sp.groupby("column").mean()                        # column x draw: mean of species
F1 = {col: sp.loc[col] for col in mean_sp.index}             # species x draw
D = {col: F1[col] - F1["Received"] for col in F1}            # difference to the received model
mean_d = {col: D[col].mean() for col in D}                   # per draw

TABLE = {"Received": (0.681, 0.009), "A1 k10": (0.392, 0.042), "A1 bg": (0.492, 0.034),
         "A1 bgknown": (0.556, 0.031), "A1 frz": (0.453, 0.030), "A2 k10": (0.323, 0.057),
         "A2 bg": (0.456, 0.026), "A2 bgknown": (0.540, 0.044)}   # task2_a2_pc24_2026-12-07.md
for col, (m, s) in TABLE.items():
    r = mean_sp.loc[col]
    assert abs(r.mean() - m) < 6e-4 and abs(r.std(ddof=1) - s) < 6e-4, (col, r.mean(), r.std())
    print(f"{col:11s} {r.mean():.3f} ± {r.std(ddof=1):.3f}   gap {mean_d[col].mean():+.3f}")
for col in ("A1 bgknown", "A2 bgknown"):
    print(col, " ".join(f"{s}:{D[col].loc[s].mean():+.3f}" for s in SPECIES))


# %% helpers (as in make_adapt_figs_ppt.py) -----------------------------------------
def canvas():
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    return fig, ax


def axes_in(fig, x, y, w, h):
    """Axes placed in inches on the canvas."""
    return fig.add_axes([x / W, y / H, w / W, h / H])


def all_texts(fig):
    out = []
    for a in fig.axes:
        out += [t for t in a.texts]
        if a.axison:
            out += [t for t in a.get_xticklabels() + a.get_yticklabels()]
            out += [a.xaxis.label, a.yaxis.label]
    for lg in fig.legends:
        out += lg.get_texts()
    return [t for t in out if t.get_visible() and t.get_text()]


def check_layout(fig, name, pad_in=0.03):
    """Fail if any two texts overlap (with padding) or a text leaves the canvas."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pad = pad_in * DPI
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in all_texts(fig)]
    fb = fig.bbox
    problems = []
    for txt, b in boxes:
        if b.x0 < 0 or b.y0 < 0 or b.x1 > fb.x1 or b.y1 > fb.y1:
            problems.append(f"outside canvas: {txt!r}")
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        if (b1.x0 - pad < b2.x1 and b2.x0 - pad < b1.x1 and
                b1.y0 - pad < b2.y1 and b2.y0 - pad < b1.y1):
            problems.append(f"overlap: {t1!r} / {t2!r}")
    if problems:
        raise SystemExit(f"{name}: layout problems\n  " + "\n  ".join(problems))
    print(f"{name}: {len(boxes)} texts, no overlaps")


def save(fig, name):
    check_layout(fig, name)
    for ext in ("png", "svg"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=DPI, facecolor="white")
    plt.close(fig)


def row_axes(fig, x, y, w, h, xlim, ylim, grid, ticks, ticklabels, ref):
    """Plot area with rows instead of a y axis; `ref` is the x of the received model.
    Grid lines at `grid`, numbers only at `ticks`."""
    a = axes_in(fig, x, y, w, h)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    a.set_yticks([])
    a.set_xlim(*xlim)
    a.set_ylim(*ylim)
    a.set_xticks(ticks)
    a.set_xticklabels(ticklabels)
    a.tick_params(labelsize=FS_AX, length=4)
    a.spines["bottom"].set_bounds(grid[0], grid[-1])
    for t in grid:
        if abs(t - ref) > 0.03:                            # no grid line next to the line
            a.axvline(t, color=GRID, lw=1.0, zorder=0)
    a.axvline(ref, color=INK, lw=3.6, zorder=2)            # the received model
    return a


def lollipop(a, ref, y, draws, color, big=False):
    """Stem from the received model to the mean of the draws, the draws as small dots."""
    m = float(draws.mean())
    a.plot([ref, m], [y, y], color=color, lw=4.2 if big else 3.2, alpha=0.38, zorder=3,
           solid_capstyle="butt")
    a.scatter(list(draws), [y] * len(draws), s=26, color=color, alpha=0.5, lw=0, zorder=4)
    a.scatter([m], [y], s=300 if big else 170, color=color, edgecolor="white", lw=1.4,
              zorder=5)
    return m


def y_in(ax_y, ax_h, ylim, v):
    return ax_y + ax_h * (v - ylim[0]) / (ylim[1] - ylim[0])


def x_in(ax_x, ax_w, xlim, v):
    return ax_x + ax_w * (v - xlim[0]) / (xlim[1] - xlim[0])


X_LAB = 0.3                                                # left edge of the row labels


def row_line(a, ax_x, ax_w, y, x0_in=None, color=GRID, lw=1.0):
    """Light horizontal line at row height y, from x0_in (inches on the canvas; default: the
    left edge of the plot) to the right edge of the plot."""
    lo, hi = a.get_xlim()
    x0 = lo if x0_in is None else lo + (x0_in - ax_x) / ax_w * (hi - lo)
    a.plot([x0, hi], [y, y], color=color, lw=lw, zorder=0.5, clip_on=False,
           solid_capstyle="butt")


# %% figure 1: per species, distance to the received model ---------------------------
fig, c = canvas()
FT, PL = "A1 bgknown", "A2 bgknown"
assert D[FT].min().min() > -0.42 and D[PL].min().min() > -0.42
XLIM = (-0.44, 0.075)
grid = [-0.4, -0.3, -0.2, -0.1, 0.0]
N = len(SPECIES)
Y_MEAN, OFF = -1.45, 0.2
YLIM = (Y_MEAN - 0.7, N - 0.4)
ax_x, ax_y, ax_w, ax_h = 3.2, 0.95, 9.3, 3.85
a = row_axes(fig, ax_x, ax_y, ax_w, ax_h, XLIM, YLIM, grid, [-0.4, -0.2, 0.0],
             ["−0.4", "−0.2", "0"], 0.0)
a.set_xlabel("Difference in F1 to the received model", fontsize=FS_AX)
a.xaxis.set_label_coords((x_in(ax_x, ax_w, XLIM, -0.2) - ax_x) / ax_w, -0.135)
for k in range(N - 1):                                     # between the species
    row_line(a, ax_x, ax_w, k + 0.5, X_LAB)
row_line(a, ax_x, ax_w, -0.62, X_LAB, color=RULE, lw=1.3)  # above the mean row

top = ax_y + ax_h + 0.3
c.text(x_in(ax_x, ax_w, XLIM, 0.0), top, "Received model", ha="center", va="center",
       fontsize=FS, fontweight="bold")
fig.legend([Line2D([], [], marker="o", ls="", ms=13, color=B2),
            Line2D([], [], marker="o", ls="", ms=13, color=PC)],
           ["Fine-tuning", "PlantCLEF head"], frameon=False, ncol=2, loc="center left",
           bbox_to_anchor=((ax_x - 0.15) / W, top / H), fontsize=FS, handlelength=1.0,
           handletextpad=0.3, columnspacing=1.8)

for i, s in enumerate(SPECIES):
    y = N - 1 - i
    lollipop(a, 0.0, y + OFF, D[FT].loc[s], B2)
    lollipop(a, 0.0, y - OFF, D[PL].loc[s], PC)
    c.text(X_LAB, y_in(ax_y, ax_h, YLIM, y), s.replace("_", ". "), ha="left", va="center",
           fontsize=FS, style="italic")

c.text(X_LAB, y_in(ax_y, ax_h, YLIM, Y_MEAN), "Mean of species", ha="left", va="center",
       fontsize=FS, fontweight="bold")
for col, color, off in ((FT, B2, 0.28), (PL, PC, -0.28)):
    m = lollipop(a, 0.0, Y_MEAN + off, mean_d[col], color, big=True)
    a.text(mean_d[col].min() - 0.012, Y_MEAN + off, f"{m:+.2f}".replace("-", "−"),
           ha="right", va="center", fontsize=FS, fontweight="bold")
save(fig, "task2_result1_vs_received_ppt")


# %% figure 2: ablation, mean of the 6 species ---------------------------------------
fig, c = canvas()
GROUPS = [("Fine-tuning", B2,
           [("A1 k10", "10 tiles"), ("A1 bg", "+ Background"), ("A1 bgknown", "+ Bg & known"),
            ("A1 frz", "Frozen encoder")]),
          ("PlantCLEF head", PC,
           [("A2 k10", "10 tiles"), ("A2 bg", "+ Background"), ("A2 bgknown", "+ Bg & known")])]
REF = float(mean_sp.loc["Received"].mean())
assert mean_sp.min().min() > 0.2                            # every draw inside the grid
XLIM = (0.185, 0.815)
grid = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
YLIM = (-0.7, 9.0)
ax_x, ax_y, ax_w, ax_h = 3.2, 0.95, 9.3, 3.85
a = row_axes(fig, ax_x, ax_y, ax_w, ax_h, XLIM, YLIM, grid, [0.2, 0.4, 0.6, 0.8],
             ["0.2", "0.4", "0.6", "0.8"], REF)
a.set_xlabel("F1 of the new species, mean of 6 species", fontsize=FS_AX)
a.xaxis.set_label_coords((x_in(ax_x, ax_w, XLIM, 0.5) - ax_x) / ax_w, -0.135)
c.text(x_in(ax_x, ax_w, XLIM, REF), ax_y + ax_h + 0.3, f"Received model  {REF:.2f}",
       ha="center", va="center", fontsize=FS, fontweight="bold")

y = 8.35
for name, color, rows in GROUPS:
    yy = y_in(ax_y, ax_h, YLIM, y)
    c.scatter([X_LAB + 0.1], [yy], s=170, color=color, zorder=5)
    c.text(X_LAB + 0.32, yy, name, ha="left", va="center", fontsize=FS, fontweight="bold")
    y -= 1.0
    for col, label in rows:
        best = col.endswith("bgknown")
        row_line(a, ax_x, ax_w, y)
        m = lollipop(a, REF, y, mean_sp.loc[col], color, big=best)
        if best:                                           # numbers only on the best variants
            a.text(mean_sp.loc[col].min() - 0.012, y, f"{m:.2f}", ha="right", va="center",
                   fontsize=FS, fontweight="bold")
        c.text(X_LAB + 0.32, y_in(ax_y, ax_h, YLIM, y), label, ha="left", va="center",
               fontsize=FS - 1.5, color=INK if best else INK2)
        y -= 1.0
    y -= 0.5
save(fig, "task2_result2_ablation_ppt")
