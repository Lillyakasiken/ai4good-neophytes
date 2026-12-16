"""Result figures of the Flockenblume test (C. stoebe at Volketswil, runs of 2026-12-10) for
the final talk of 2026-12-11. Same grammar, size and colours as make_task2_results_ppt.py.

    cd <repo root> && python <this file> <repo root> <output dir>

  flockenblume_result1_ablation_ppt    the task 2 ablation on the species no model has seen:
                                       x = F1 of C. stoebe, the received model (F1 = 0, it has
                                       no output for the species) is the vertical line, every
                                       few-shot model is a dot and the stem is what its 10
                                       tiles buy. Bottom row: the reference with all labels.
  flockenblume_result2_vs_species_ppt  C. stoebe next to the six held-out species of task 2:
                                       x = F1 with 10 tiles + Bg & known, both methods

What the slide or the speaker says instead of the figure: score = F1 of the species on the
rest of the flight (92 tiles with it); small dots = the 3 draws of the 10 tiles. The
reference with all labels (rings) is ONE run per method: every tile of the flight's train
folder + the 10 tiles of draw 1 (76 tiles with the species) + the Bg & known extras, scored
on the test + val folders (26 tiles with the species). On those tiles the 10-tile models of
draw 1 (+ Bg & known) reach 0.08 (fine-tuning) and 0.16 (PlantCLEF head).
In figure 2 the six species are scored on an unseen site of a species the lab's flights
cover; C. stoebe is one flight at 2.8 mm per pixel and 0.055 % of its pixels.

Numbers: results/flockenblume/k10/cells.csv (scripts/flockenblume_adapt.py, table.md there)
and docs/plantclef2024_fewshot_results/task2_a2_pc24_cells_2026-12-07.csv. No GPU, no data
files. Mean and std (ddof = 1) over the 3 draws.
"""
import itertools
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO, OUT = sys.argv[1], sys.argv[2]
CSV_FB = f"{REPO}/results/flockenblume/k10/cells.csv"
CSV_T2 = f"{REPO}/docs/plantclef2024_fewshot_results/task2_a2_pc24_cells_2026-12-07.csv"

W, H = 12.8, 5.5           # inches, as the flow chart
DPI = 300

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e6e5e1"
RULE = "#bdbcb5"            # the line above the summary rows
B2 = "#2a78d6"             # fine-tuning of the MiT-b2 received model
PC = "#eb6834"             # PlantCLEF head

FS = 16                    # row labels
FS_AX = 13.5               # axis

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "svg.fonttype": "path"})

# %% data -------------------------------------------------------------------------
fb = pd.read_csv(CSV_FB)
assert set(fb.flight) == {"Volketswil"} and set(fb.draw) == {1, 2, 3}
few = fb[fb.variant != "full"].set_index(["arm", "variant", "draw"]).rest_F1.unstack("draw")
assert few.shape == (8, 3) and few.notna().all().all()       # 4 + 3 models + received
assert (few.loc[("received", "k0")] == 0).all()              # no output for the species
full = fb[fb.variant == "full"].set_index("arm").holdout_F1  # one run per method (draw 1)
assert set(full.index) == {"ft", "head"}

TABLE = {("ft", "tiles"): (0.221, 0.179), ("ft", "bg"): (0.241, 0.147),
         ("ft", "bgknown"): (0.150, 0.167), ("ft", "frz"): (0.127, 0.123),
         ("head", "tiles"): (0.216, 0.060), ("head", "bg"): (0.271, 0.104),
         ("head", "bgknown"): (0.263, 0.165)}                # results/flockenblume/k10/table.md
for key, (m, s) in TABLE.items():
    r = few.loc[key]
    assert abs(r.mean() - m) < 6e-4 and abs(r.std(ddof=1) - s) < 6e-4, (key, r.mean(), r.std())
    print(f"{key[0]:4s} {key[1]:8s} {r.mean():.3f} ± {r.std(ddof=1):.3f}   draws "
          + " ".join(f"{v:.3f}" for v in r))
assert abs(full["ft"] - 0.578) < 6e-4 and abs(full["head"] - 0.636) < 6e-4
print(f"all labels (test + val folders): fine-tuning {full['ft']:.3f}, head {full['head']:.3f}")

SPECIES = ["B_davidii", "R_typhina", "S_inaequidens", "A_altissima", "R_japonica",
           "B_orientalis"]                                   # order of the tables
t2 = pd.read_csv(CSV_T2)
assert len(t2) == 288 and set(t2.species) == set(SPECIES)
sp = (t2.groupby(["column", "species", "draw"]).F1.mean().unstack("draw")
        .reindex(SPECIES, level="species"))                  # mean over the sites of a species
mean_sp = sp.groupby("column").mean()                        # column x draw: mean of species
for col, (m, s) in {"A1 bgknown": (0.556, 0.031), "A2 bgknown": (0.540, 0.044)}.items():
    r = mean_sp.loc[col]                                     # task2_a2_pc24_2026-12-07.md
    assert abs(r.mean() - m) < 6e-4 and abs(r.std(ddof=1) - s) < 6e-4, (col, r.mean(), r.std())


# %% helpers (as in make_task2_results_ppt.py) ---------------------------------------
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
    fb_ = fig.bbox
    problems = []
    for txt, b in boxes:
        if b.x0 < 0 or b.y0 < 0 or b.x1 > fb_.x1 or b.y1 > fb_.y1:
            problems.append(f"outside canvas: {txt!r}")
    for (t1, b1), (t2_, b2) in itertools.combinations(boxes, 2):
        if (b1.x0 - pad < b2.x1 and b2.x0 - pad < b1.x1 and
                b1.y0 - pad < b2.y1 and b2.y0 - pad < b1.y1):
            problems.append(f"overlap: {t1!r} / {t2_!r}")
    if problems:
        raise SystemExit(f"{name}: layout problems\n  " + "\n  ".join(problems))
    print(f"{name}: {len(boxes)} texts, no overlaps")


def save(fig, name):
    check_layout(fig, name)
    for ext in ("png", "svg"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=DPI, facecolor="white")
    plt.close(fig)


def row_axes(fig, x, y, w, h, xlim, ylim, grid, ticks, ticklabels, ref=None):
    """Plot area with rows instead of a y axis; `ref` is the x of the received model (None:
    no such line). Grid lines at `grid`, numbers only at `ticks`."""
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
        if ref is None or abs(t - ref) > 0.03:             # no grid line next to the line
            a.axvline(t, color=GRID, lw=1.0, zorder=0)
    if ref is not None:
        a.axvline(ref, color=INK, lw=3.6, zorder=2)        # the received model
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


def dot_range(a, y, draws, color, big=False):
    """No reference here: the mean of the draws as a dot, the draws as small dots on a thin
    line from the lowest to the highest."""
    m = float(draws.mean())
    a.plot([draws.min(), draws.max()], [y, y], color=color, lw=1.6, alpha=0.38, zorder=3,
           solid_capstyle="butt")
    a.scatter(list(draws), [y] * len(draws), s=26, color=color, alpha=0.5, lw=0, zorder=4)
    a.scatter([m], [y], s=300 if big else 170, color=color, edgecolor="white", lw=1.4,
              zorder=5)
    return m


def ring(a, x, y, color):
    """One run, not a mean of draws: an open circle."""
    a.scatter([x], [y], s=210, facecolor="white", edgecolor=color, lw=3.0, zorder=5)


def y_in(ax_y, ax_h, ylim, v):
    return ax_y + ax_h * (v - ylim[0]) / (ylim[1] - ylim[0])


def x_in(ax_x, ax_w, xlim, v):
    return ax_x + ax_w * (v - xlim[0]) / (xlim[1] - xlim[0])


X_LAB = 0.3                                                # left edge of the row labels
NUM_DX = 0.014                                             # number: right of the highest draw


def row_line(a, ax_x, ax_w, y, x0_in=None, color=GRID, lw=1.0):
    """Light horizontal line at row height y, from x0_in (inches on the canvas; default: the
    left edge of the plot) to the right edge of the plot."""
    lo, hi = a.get_xlim()
    x0 = lo if x0_in is None else lo + (x0_in - ax_x) / ax_w * (hi - lo)
    a.plot([x0, hi], [y, y], color=color, lw=lw, zorder=0.5, clip_on=False,
           solid_capstyle="butt")


# %% figure 1: the ablation on C. stoebe ---------------------------------------------
fig, c = canvas()
GROUPS = [("Fine-tuning", B2, "ft",
           [("tiles", "10 tiles"), ("bg", "+ Background"), ("bgknown", "+ Bg & known"),
            ("frz", "Frozen encoder")]),
          ("PlantCLEF head", PC, "head",
           [("tiles", "10 tiles"), ("bg", "+ Background"), ("bgknown", "+ Bg & known")])]
REF = 0.0                                                  # the received model
assert few.max().max() < 0.5 and full.max() < 0.68         # numbers and rings inside the grid
XLIM = (-0.018, 0.715)
grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
Y_ALL, OFF_ALL = -1.75, 0.3                                # the row of the reference
YLIM = (Y_ALL - 0.75, 9.0)
ax_x, ax_y, ax_w, ax_h = 3.2, 0.95, 9.3, 3.85
a = row_axes(fig, ax_x, ax_y, ax_w, ax_h, XLIM, YLIM, grid, [0.0, 0.2, 0.4, 0.6],
             ["0", "0.2", "0.4", "0.6"], REF)
a.set_xlabel("F1 of the new species, C. stoebe", fontsize=FS_AX)
a.xaxis.set_label_coords((x_in(ax_x, ax_w, XLIM, 0.35) - ax_x) / ax_w, -0.135)
c.text(x_in(ax_x, ax_w, XLIM, REF) - 0.06, ax_y + ax_h + 0.3, "Received model  0",
       ha="left", va="center", fontsize=FS, fontweight="bold")

y = 8.35
for name, color, arm, rows in GROUPS:
    yy = y_in(ax_y, ax_h, YLIM, y)
    c.scatter([X_LAB + 0.1], [yy], s=170, color=color, zorder=5)
    c.text(X_LAB + 0.32, yy, name, ha="left", va="center", fontsize=FS, fontweight="bold")
    y -= 1.0
    for variant, label in rows:
        d = few.loc[(arm, variant)]
        row_line(a, ax_x, ax_w, y)
        m = lollipop(a, REF, y, d, color)
        a.text(d.max() + NUM_DX, y, f"{m:.2f}", ha="left", va="center", fontsize=FS - 1.5,
               fontweight="bold")
        c.text(X_LAB + 0.32, y_in(ax_y, ax_h, YLIM, y), label, ha="left", va="center",
               fontsize=FS - 1.5, color=INK2)
        y -= 1.0
    y -= 0.5

row_line(a, ax_x, ax_w, Y_ALL + 0.85, X_LAB, color=RULE, lw=1.3)   # above the reference
c.text(X_LAB, y_in(ax_y, ax_h, YLIM, Y_ALL), "All labels (76 tiles)", ha="left", va="center",
       fontsize=FS, fontweight="bold")
for arm, color, off, side in (("ft", B2, OFF_ALL, -1), ("head", PC, -OFF_ALL, 1)):
    ring(a, full[arm], Y_ALL + off, color)                 # numbers on the outer sides
    a.text(full[arm] + side * (NUM_DX + 0.008), Y_ALL + off, f"{full[arm]:.2f}",
           ha="right" if side < 0 else "left", va="center", fontsize=FS, fontweight="bold")
save(fig, "flockenblume_result1_ablation_ppt")


# %% figure 2: C. stoebe next to the six held-out species (10 tiles + Bg & known) -----
fig, c = canvas()
FT, PL = "A1 bgknown", "A2 bgknown"
fb_ft, fb_pl = few.loc[("ft", "bgknown")], few.loc[("head", "bgknown")]
XLIM = (-0.02, 1.02)
grid = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
N = len(SPECIES)
OFF, OFF_SUM = 0.21, 0.36
Y_MEAN, Y_NEW = -1.55, -3.3
YLIM = (Y_NEW - 0.8, N - 0.4)
ax_x, ax_y, ax_w, ax_h = 3.2, 0.95, 9.3, 3.85
a = row_axes(fig, ax_x, ax_y, ax_w, ax_h, XLIM, YLIM, grid, grid,
             ["0", "0.2", "0.4", "0.6", "0.8", "1"])
a.set_xlabel("F1 of the new species: 10 tiles + Bg & known", fontsize=FS_AX)
a.xaxis.set_label_coords((x_in(ax_x, ax_w, XLIM, 0.5) - ax_x) / ax_w, -0.135)
for k in range(N - 1):                                     # between the species
    row_line(a, ax_x, ax_w, k + 0.5, X_LAB)
row_line(a, ax_x, ax_w, -0.62, X_LAB, color=RULE, lw=1.3)  # above the mean row
row_line(a, ax_x, ax_w, (Y_MEAN + Y_NEW) / 2, X_LAB, color=RULE, lw=1.3)

fig.legend([Line2D([], [], marker="o", ls="", ms=13, color=B2),
            Line2D([], [], marker="o", ls="", ms=13, color=PC)],
           ["Fine-tuning", "PlantCLEF head"], frameon=False, ncol=2, loc="center left",
           bbox_to_anchor=((ax_x - 0.15) / W, (ax_y + ax_h + 0.3) / H), fontsize=FS,
           handlelength=1.0, handletextpad=0.3, columnspacing=1.8)

for i, s in enumerate(SPECIES):
    y = N - 1 - i
    dot_range(a, y + OFF, sp.loc[FT].loc[s], B2)
    dot_range(a, y - OFF, sp.loc[PL].loc[s], PC)
    c.text(X_LAB, y_in(ax_y, ax_h, YLIM, y), s.replace("_", ". "), ha="left", va="center",
           fontsize=FS, style="italic")

SUMMARY = [(Y_MEAN, "Mean of 6 species", {}, mean_sp.loc[FT], mean_sp.loc[PL], False),
           (Y_NEW, "C. stoebe", {"style": "italic"}, fb_ft, fb_pl, True)]
for y, label, style, d_ft, d_pl, big in SUMMARY:
    c.text(X_LAB, y_in(ax_y, ax_h, YLIM, y), label, ha="left", va="center", fontsize=FS,
           fontweight="bold", **style)
    for d, color, off in ((d_ft, B2, OFF_SUM), (d_pl, PC, -OFF_SUM)):
        m = dot_range(a, y + off, d, color, big=big)
        a.text(max(d.max(), m) + NUM_DX + 0.008, y + off, f"{m:.2f}", ha="left", va="center",
               fontsize=FS, fontweight="bold")
save(fig, "flockenblume_result2_vs_species_ppt")
