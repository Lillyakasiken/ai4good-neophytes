"""Figures for the three result slides, in the style and size of make_slide_figs_ppt.py.

    python make_result_figs_ppt.py <repo root> <output dir>

All test scores are read from the test.py outputs (best checkpoint, compute_auc=False)
in <repo root>/lightning_logs. Validation scores and run times are copied from the
training logs and lightning_logs/queue_2026-10-1*/status.txt.
"""
import sys
import glob
import json
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

REPO, OUT = sys.argv[1], sys.argv[2]
W, H = 16.54 / 2.54, 15.9 / 2.54   # inches
DPI = 300

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e1"
TRAIN = "#2a78d6"
TRAIN_BG = "#e3eefb"
TEST = "#eb6834"
TEST_BG = "#fde6dc"
BG_GREY = "#c9c8c3"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "svg.fonttype": "path"})

# %% data -------------------------------------------------------------------------
# Confusion matrices are in label order: 0 background, 1 B. davidii, 2 R. typhina,
# 3 R. japonica, 4 B. orientalis, 5 S. inaequidens, 6 A. altissima.
BG, RT, SI, AA = 0, 2, 5, 6

RUNS = [  # label, crop, fold, seed, test dir glob, val species F1, hours (train.py incl. its test pass)
    ("1024 · cv3 · s42", 1024, "cv3", 42,
     "20261008_194342.853965_np_cv3_Unet_mit_b2_1024_s42/test_20261012_215934*", 0.859, 57.8),
    ("512 · cv3 · s42", 512, "cv3", 42, "20261013_002801*/test_*", 0.818, 7.61),
    ("512 · cv3 · s43", 512, "cv3", 43, "20261013_091733*/test_*", 0.810, 7.59),
    ("512 · cv1 · s42", 512, "cv1", 42, "20261013_180723*/test_*", 0.823, 8.96),
    ("512 · cv1 · s43", 512, "cv1", 43, "20261014_034222*/test_*", 0.812, 8.75),
]

runs = []
for label, crop, fold, seed, pat, val, hours in RUNS:
    (d,) = glob.glob(f"{REPO}/lightning_logs/{pat}/quantitative")
    m = json.load(open(f"{d}/metrics_semseg.json"))
    cm = np.load(f"{d}/confusion_matrix.npy").astype(float)
    runs.append(dict(label=label, crop=crop, fold=fold, seed=seed, val=val, hours=hours,
                     test=m["F1-avg-wo0"],
                     rec=np.diag(cm) / cm.sum(1), prec=np.diag(cm) / cm.sum(0),
                     pred_col=cm / cm.sum(0, keepdims=True),
                     true_row=cm / cm.sum(1, keepdims=True)))
for r in runs:
    print(f"{r['label']}: val {r['val']:.3f} test {r['test']:.3f}")


# %% helpers ----------------------------------------------------------------------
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


def style(a):
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    a.tick_params(labelsize=9.5, length=3)


def all_texts(fig):
    out = []
    for a in fig.axes:
        out += [t for t in a.texts]
        if a.axison:   # the canvas axes is hidden, its tick labels are not drawn
            out += [t for t in a.get_xticklabels() + a.get_yticklabels()]
            out += [a.xaxis.label, a.yaxis.label]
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


def run_style(r):
    """1024 in orange; 512 in blue, circles for cv3 and squares for cv1."""
    color = TEST if r["crop"] == 1024 else TRAIN
    marker = "s" if r["fold"] == "cv1" else "o"
    return color, marker


# %% result 1: validation vs test -------------------------------------------------
fig, c = canvas()
a = axes_in(fig, 0.85, 1.35, 5.55, 4.75)
style(a)
a.spines["bottom"].set_visible(False)
a.set_xlim(-0.95, 2.05)
a.set_ylim(0.55, 0.90)
a.set_yticks([0.6, 0.7, 0.8, 0.9])
a.set_ylabel("Species F1", fontsize=10.5)
a.set_xticks([0, 1])
a.set_xticklabels(["Validation\n(training sites)", "Test\n(held-out sites)"], fontsize=10.5)
a.tick_params(axis="x", length=0)
for y in (0.6, 0.7, 0.8, 0.9):
    a.axhline(y, color=GRID, lw=0.8, zorder=0)

for r in sorted(runs, key=lambda r: r["crop"]):
    color, marker = run_style(r)
    lw = 2.2 if r["crop"] == 1024 else 1.4
    a.plot([0, 1], [r["val"], r["test"]], color=color, lw=lw, marker=marker, ms=6,
           zorder=3 if r["crop"] == 1024 else 2)
    a.text(1.08, r["test"], f"{r['test']:.3f}  {r['label']}", ha="left", va="center",
           fontsize=9.5, color=color if r["crop"] == 1024 else INK)

r1024 = runs[0]
a.text(-0.08, r1024["val"], f"1024  {r1024['val']:.3f}", ha="right", va="center",
       fontsize=9.5, color=TEST)
v512 = [r["val"] for r in runs[1:]]
a.text(-0.08, np.mean(v512), f"512 (4 runs)  {min(v512):.2f}–{max(v512):.2f}",
       ha="right", va="center", fontsize=9.5)

c.text(0.25, 0.78, "Species F1: mean F1 over the six species, background excluded.",
       ha="left", va="center", fontsize=8.5, color=INK2)
c.text(0.25, 0.53, "Checkpoint selected on validation species F1. "
       "cv = cross-validation fold, s = seed.", ha="left", va="center", fontsize=8.5,
       color=INK2)
c.text(0.25, 0.28, "Circles: fold cv3; squares: fold cv1.", ha="left", va="center",
       fontsize=8.5, color=INK2)
save(fig, "result1_val_vs_test_ppt")


# %% result 2: failure modes ------------------------------------------------------
fig, c = canvas()

# A: where the R. typhina predictions come from
c.text(0.12, H - 0.25, "A   Pixels predicted as R. typhina, by reference class",
       ha="left", va="center", fontsize=10.5, fontweight="bold")
a = axes_in(fig, 1.45, 3.75, 4.85, 1.95)
style(a)
a.spines["left"].set_visible(False)
segs = [("R. typhina", TRAIN, lambda p: p[RT]),
        ("A. altissima", TEST, lambda p: p[AA]),
        ("Background", BG_GREY, lambda p: p[BG])]
other = max(1 - r["pred_col"][[RT, AA, BG], RT].sum() for r in runs)
ylabels = []
for i, r in enumerate(runs):
    y = len(runs) - 1 - i
    p = r["pred_col"][:, RT]
    left = 0
    for name, color, f in segs:
        v = max(f(p), 0)
        a.barh(y, v, left=left, color=color, height=0.68, edgecolor="white", lw=0.6)
        if v >= 0.07:
            a.text(left + v / 2, y, f"{v:.0%}", ha="center", va="center", fontsize=9,
                   color="white" if color in (TRAIN, TEST) else INK)
        left += v
    ylabels.append((y, r["label"]))
a.set_yticks([y for y, _ in ylabels])
a.set_yticklabels([l for _, l in ylabels], fontsize=9.5)
a.tick_params(axis="y", length=0)
a.set_xlim(0, 1)
a.set_xticks([0, 0.25, 0.5, 0.75, 1])
a.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=9)
x = 1.45
for name, color, _ in segs:
    c.add_patch(Rectangle((x, 3.17), 0.16, 0.13, facecolor=color, edgecolor="none"))
    c.text(x + 0.22, 3.235, name if name != "R. typhina" else "R. typhina (correct)",
           ha="left", va="center", fontsize=9)
    x += 1.75 if name == "R. typhina" else 1.2
c.text(1.45, 2.98, f"Other species ≤ {other:.1%} per run (not shown).", ha="left",
       va="center", fontsize=8.5, color=MUTED)

# B: S. inaequidens precision vs recall
c.text(0.12, 2.75, "B   S. inaequidens: precision and recall",
       ha="left", va="center", fontsize=10.5, fontweight="bold")
b = axes_in(fig, 0.75, 0.45, 2.1, 2.05)
style(b)
b.set_xlim(0, 1)
b.set_ylim(0, 1)
b.set_xticks([0, 0.5, 1])
b.set_xticklabels(["", "0.5", "1"])
b.set_yticks([0, 0.5, 1])
b.set_yticklabels(["0", "0.5", "1"])
b.set_xlabel("Recall", fontsize=9.5, labelpad=4)
b.set_ylabel("Precision", fontsize=9.5, labelpad=4)
rr = np.linspace(0.01, 1, 200)
for f1 in (0.2, 0.4, 0.6):
    pp = f1 * rr / (2 * rr - f1)
    ok = (pp > 0) & (pp <= 1)
    b.plot(rr[ok], pp[ok], color=GRID, lw=1, ls="--", zorder=0)
for r in runs:
    color, marker = run_style(r)
    b.scatter(r["rec"][SI], r["prec"][SI], color=color, marker=marker, s=34, zorder=3,
              edgecolor="white", lw=0.5)

si = {(r["crop"], r["fold"]): [] for r in runs}
for r in runs:
    si[(r["crop"], r["fold"])].append(r)


def rng(rs, key, idx, pct=False):
    if key == "bg_of_pred":     # share of the predictions of class idx that are background
        vals = [r["pred_col"][BG, idx] for r in rs]
    elif key == "bg_of_true":   # share of the pixels of class idx predicted as background
        vals = [r["true_row"][idx, BG] for r in rs]
    else:
        vals = [r[key][idx] for r in rs]
    lo, hi = min(vals), max(vals)
    fmt = (lambda v: f"{v:.0%}") if pct else (lambda v: f"{v:.2f}")
    if abs(hi - lo) < 0.005:
        return fmt(lo)
    return f"{lo * 100:.0f}–{fmt(hi)}" if pct else f"{fmt(lo)}–{fmt(hi)}"


notes = [
    (TEST, "1024 · cv3", [f"recall {rng(si[(1024, 'cv3')], 'rec', SI)}, "
                          f"precision {rng(si[(1024, 'cv3')], 'prec', SI)}",
                          f"{rng(si[(1024, 'cv3')], 'bg_of_true', SI, pct=True)} of its pixels predicted as background"]),
    (TRAIN, "512 · cv3 (2 seeds)", [f"recall {rng(si[(512, 'cv3')], 'rec', SI)}, "
                                    f"precision {rng(si[(512, 'cv3')], 'prec', SI)}",
                                    f"{rng(si[(512, 'cv3')], 'bg_of_true', SI, pct=True)} of its pixels predicted as background"]),
    (TRAIN, "512 · cv1 (2 seeds)", [f"recall {rng(si[(512, 'cv1')], 'rec', SI)}, "
                                    f"precision {rng(si[(512, 'cv1')], 'prec', SI)}",
                                    f"{rng(si[(512, 'cv1')], 'bg_of_pred', SI, pct=True)} of predictions are background"]),
]
y = 2.4
for color, head, lines in notes:
    c.text(3.25, y, head, ha="left", va="center", fontsize=9.5, fontweight="bold",
           color=color)
    for ln in lines:
        y -= 0.21
        c.text(3.25, y, ln, ha="left", va="center", fontsize=9, color=INK2)
    y -= 0.34
c.text(3.25, 0.2, "Dashed: F1 = 0.2, 0.4, 0.6. Circles cv3, squares cv1.",
       ha="left", va="center", fontsize=8.5, color=MUTED)
save(fig, "result2_failure_modes_ppt")


# %% result 3: 512 vs 1024, seeds, cost -------------------------------------------
fig, c = canvas()
c.text(0.12, H - 0.25, "A   Test species F1 per run", ha="left", va="center",
       fontsize=10.5, fontweight="bold")
a = axes_in(fig, 1.0, 2.75, 5.3, 3.0)
style(a)
pos = {(1024, "cv3"): 0, (512, "cv3"): 1, (512, "cv1"): 2.4}
a.set_xlim(-0.9, 3.25)
a.set_ylim(0.55, 0.78)
a.set_yticks([0.55, 0.60, 0.65, 0.70, 0.75])
a.set_ylabel("Species F1 (test)", fontsize=10)
for yy in (0.6, 0.65, 0.7, 0.75):
    a.axhline(yy, color=GRID, lw=0.8, zorder=0)
a.set_xticks(list(pos.values()))
a.set_xticklabels(["1024 px\ncv3", "512 px\ncv3", "512 px\ncv1"], fontsize=10)
a.tick_params(axis="x", length=0)
for key, x in pos.items():
    rs = si[key]
    color = TEST if key[0] == 1024 else TRAIN
    marker = "s" if key[1] == "cv1" else "o"
    for r in rs:
        a.scatter(x, r["test"], color=color, marker=marker, s=46, zorder=3)
        a.text(x - 0.12, r["test"], f"s{r['seed']}  {r['test']:.3f}", ha="right",
               va="center", fontsize=9)
    if len(rs) == 2:
        lo, hi = sorted(r["test"] for r in rs)
        a.plot([x + 0.14, x + 0.2, x + 0.2, x + 0.14], [lo, lo, hi, hi], color=INK2, lw=1)
        a.text(x + 0.27, (lo + hi) / 2, f"seed gap\n{hi - lo:.3f}", ha="left",
               va="center", fontsize=9, color=INK2)
a.text(1.7, 0.565, "fold gap (512, seed means): "
       f"{np.mean([r['test'] for r in si[(512, 'cv1')]]) - np.mean([r['test'] for r in si[(512, 'cv3')]]):.3f}",
       ha="center", va="center", fontsize=9, color=INK2)

c.text(0.12, 2.05, "B   GPU time per run (training and test pass, one L40S)",
       ha="left", va="center", fontsize=10.5, fontweight="bold")
b = axes_in(fig, 1.45, 0.75, 4.2, 1.0)
style(b)
b.spines["left"].set_visible(False)
bars = [("1024 · cv3", runs[0]["hours"], TEST),
        ("512 · cv3", np.mean([r["hours"] for r in si[(512, "cv3")]]), TRAIN),
        ("512 · cv1", np.mean([r["hours"] for r in si[(512, "cv1")]]), TRAIN)]
for i, (lab, h, color) in enumerate(bars):
    y = len(bars) - 1 - i
    b.barh(y, h, color=color, height=0.62)
    b.text(h + 0.8, y, f"{h:.1f} h", ha="left", va="center", fontsize=9.5)
b.set_yticks([2, 1, 0])
b.set_yticklabels([l for l, _, _ in bars], fontsize=9.5)
b.tick_params(axis="y", length=0)
b.set_xlim(0, 66)
b.set_xticks([0, 20, 40, 60])
b.tick_params(axis="x", labelsize=9)
c.text(0.25, 0.22, "1024 px: 50 epochs; 512 px: 30 epochs. 512 px times are means of two seeds.",
       ha="left", va="center", fontsize=8.5, color=INK2)
save(fig, "result3_crop_size_seeds_ppt")
