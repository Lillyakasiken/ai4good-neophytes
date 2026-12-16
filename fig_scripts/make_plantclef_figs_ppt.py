"""Figures for the three PlantCLEF slides, in the style and size of make_result_figs_ppt.py.

    cd <repo root> && python <this file> <repo root> <output dir>

Test scores and confusion matrices are read from the test.py outputs in lightning_logs
(best checkpoint), validation curves from the local wandb files, both through
scripts/plot_vit_512.py. Note: metrics_semseg.json stores per-class arrays in display
order, confusion_matrix.npy in class-index order (configs/data/neophytes_names_colors.yaml).
"""
import os
import sys
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle

REPO, OUT = sys.argv[1], sys.argv[2]
os.chdir(REPO)
sys.path.insert(0, f"{REPO}/scripts")
import plot_vit_512 as pv  # noqa: E402

W, H = 16.54 / 2.54, 15.9 / 2.54   # inches
DPI = 300

INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e1"
B2 = "#2a78d6"
B2_BG = "#e3eefb"
PC = "#eb6834"
PC_BG = "#fde6dc"
DINO = "#8a8984"
BAND = "#f1f0ec"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "svg.fonttype": "path"})

# %% data -------------------------------------------------------------------------
# confusion matrix, class-index order
CONF_IDX = {"A. altissima": 6, "R. typhina": 2, "B. davidii": 1, "R. japonica": 3,
            "B. orientalis": 4, "S. inaequidens": 5}
SPECIES = ["A. altissima", "R. typhina", "B. davidii", "R. japonica", "B. orientalis",
           "S. inaequidens"]   # display order, tallest first
ENC = {"mit_b2": ("MiT-b2", B2), "vitb14_pc24": ("PlantCLEF", PC),
       "vitb14_dinov2": ("DINOv2", DINO)}

runs = pv.load_runs()
pv.load_val_curves(runs)
R = {(r["enc"], r["fold"], r["seed"]): r for r in runs.values()}
for k, r in sorted(R.items()):
    print(k, f"test {r['semseg']['F1-avg-wo0']:.3f}", "val", r["history"][:2])


# %% helpers (as in make_result_figs_ppt.py) --------------------------------------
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
        if a.axison:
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


# %% figure 1: the one difference that matters ------------------------------------
# Kept sparse on purpose: the other differences are in the speaker notes.
fig, c = canvas()
cols = [(1.7, "MiT-b2 (baseline)", B2, B2_BG, "ImageNet photos", "24 M parameters", 6,
         "1 cm tokens", "the object fills one token"),
        (4.8, "PlantCLEF ViT", PC, PC_BG, "1.4 M plant photos", "86 M parameters", 2,
         "3 cm tokens", "the object is ≈ 9% of a token")]
cw, s = 2.7, 2.3
y_grid = 2.05
for xc, title, color, bg, data, size, n, tok, share in cols:
    c.add_patch(FancyBboxPatch((xc - cw / 2, H - 0.72), cw, 0.5,
                               boxstyle="round,pad=0,rounding_size=0.06", facecolor=color,
                               edgecolor="none"))
    c.text(xc, H - 0.47, title, ha="center", va="center", fontsize=13, fontweight="bold",
           color="white")
    c.text(xc, H - 1.1, data, ha="center", va="center", fontsize=12)
    c.text(xc, H - 1.45, size, ha="center", va="center", fontsize=12, color=INK2)
    x = xc - s / 2
    c.add_patch(Rectangle((x, y_grid), s, s, facecolor=bg, edgecolor=color, lw=1.6))
    for k in range(1, n):
        c.plot([x + k * s / n] * 2, [y_grid, y_grid + s], color=color, lw=0.9)
        c.plot([x, x + s], [y_grid + k * s / n] * 2, color=color, lw=0.9)
    # a 1 cm object at the same ground position in both squares
    c.add_patch(Circle((x + 4.5 * s / 6, y_grid + 4.5 * s / 6), s / 12, facecolor=INK,
                       edgecolor="none", zorder=5))
    c.text(xc, y_grid - 0.3, tok, ha="center", va="center", fontsize=13, fontweight="bold",
           color=color)
    c.text(xc, y_grid - 0.62, share, ha="center", va="center", fontsize=11, color=INK2)
c.text(W / 2, 0.62, "Each square: 6 cm × 6 cm of ground, with a 1 cm object.",
       ha="center", va="center", fontsize=9.5, color=INK2)
c.text(W / 2, 0.32, "Decoder, data and loss are the same in both.",
       ha="center", va="center", fontsize=9.5, color=INK2)
save(fig, "plantclef1_encoders_ppt")


# %% figure 2: test results ---------------------------------------------------------
fig, c = canvas()
c.text(0.12, H - 0.25, "A   Test species F1, paired by fold and seed", ha="left",
       va="center", fontsize=10.5, fontweight="bold")
a = axes_in(fig, 0.85, 3.55, 5.45, 2.3)
style(a)
pairs = [("cv3", 42), ("cv3", 43), ("cv1", 42), ("cv1", 43)]
xs = [0, 1, 2.3, 3.3]
a.set_xlim(-0.5, 3.8)
a.set_ylim(0.46, 0.78)
a.set_yticks([0.5, 0.6, 0.7])
a.set_ylabel("Species F1 (test)", fontsize=10)
for yy in (0.5, 0.6, 0.7):
    a.axhline(yy, color=GRID, lw=0.8, zorder=0)
a.set_xticks(xs)
a.set_xticklabels([f"{f} · s{s}" for f, s in pairs], fontsize=9.5)
a.tick_params(axis="x", length=0)
for x, (f, s) in zip(xs, pairs):
    b2 = R[("mit_b2", f, s)]["semseg"]["F1-avg-wo0"]
    pc = R[("vitb14_pc24", f, s)]["semseg"]["F1-avg-wo0"]
    a.plot([x, x], [b2, pc], color=INK2, lw=1, zorder=1)
    a.scatter(x, b2, color=B2, s=46, zorder=3)
    a.scatter(x, pc, color=PC, s=46, zorder=3)
    a.text(x + 0.1, (b2 + pc) / 2, f"{pc - b2:+.3f}", ha="left", va="center", fontsize=9,
           color=INK2)
    nudge = 0.012 if abs(b2 - pc) < 0.025 else 0   # keep near-equal labels apart
    a.text(x - 0.1, b2 + nudge, f"{b2:.3f}", ha="right", va="center", fontsize=8.5, color=B2)
    a.text(x - 0.1, pc - nudge, f"{pc:.3f}", ha="right", va="center", fontsize=8.5, color=PC)
    if ("vitb14_dinov2", f, s) in R:
        dn = R[("vitb14_dinov2", f, s)]["semseg"]["F1-avg-wo0"]
        a.scatter(x, dn, color=DINO, marker="D", s=30, zorder=2)
x = 0.85
for lab, color, m in (("MiT-b2", B2, "o"), ("PlantCLEF", PC, "o"), ("DINOv2 (s42 only)", DINO, "D")):
    c.plot(x, 3.08, marker=m, color=color, ms=6 if m == "o" else 5, ls="")
    c.text(x + 0.12, 3.08, lab, ha="left", va="center", fontsize=9)
    x += 1.2 if lab != "PlantCLEF" else 1.35
d = {f: np.mean([R[("vitb14_pc24", f, s)]["semseg"]["F1-avg-wo0"] -
                 R[("mit_b2", f, s)]["semseg"]["F1-avg-wo0"] for s in (42, 43)]) for f in ("cv3", "cv1")}
c.text(0.85, 2.82, f"Mean Δ PlantCLEF − MiT-b2: {(d['cv3'] + d['cv1']) / 2:+.3f}  "
       f"(cv3 {d['cv3']:+.2f}, cv1 {d['cv1']:+.2f}).  Seed gap of MiT-b2 ≈ 0.04.",
       ha="left", va="center", fontsize=9, color=INK2)

c.text(0.12, 2.45, "B   Share of species pixels predicted as background (4 runs pooled)",
       ha="left", va="center", fontsize=10.5, fontweight="bold")
b = axes_in(fig, 1.45, 0.6, 4.5, 1.65)
style(b)
b.spines["left"].set_visible(False)
miss = {}
for enc in ("mit_b2", "vitb14_pc24"):
    conf = sum(r["conf"] for r in pv.by_enc(runs, enc))
    miss[enc] = [conf[CONF_IDX[sp], 0] / conf[CONF_IDX[sp]].sum() for sp in SPECIES]
hb = 0.36
for i, sp in enumerate(SPECIES):
    yy = len(SPECIES) - 1 - i
    for j, (enc, color) in enumerate((("mit_b2", B2), ("vitb14_pc24", PC))):
        b.barh(yy + (0.19 if j == 0 else -0.19), miss[enc][i], height=hb, color=color)
    v2, vp = miss["mit_b2"][i], miss["vitb14_pc24"][i]
    b.text(max(v2, vp) + 0.02, yy, f"{v2:.0%} → {vp:.0%}", ha="left", va="center",
           fontsize=8.5, color=INK2)
b.set_yticks(range(len(SPECIES)))
b.set_yticklabels(SPECIES[::-1], fontsize=9, style="italic")
b.tick_params(axis="y", length=0)
b.set_xlim(0, 1.25)
b.set_xticks([0, 0.5, 1])
b.set_xticklabels(["0%", "50%", "100%"], fontsize=8.5)
c.text(0.12, 0.14, "Species F1: mean F1 over the six species, background excluded. "
       "Best checkpoint.", ha="left", va="center", fontsize=8.5, color=INK2)
save(fig, "plantclef2_results_ppt")


# %% figure 3: validation F1 per epoch, frozen phase -------------------------------
fig, c = canvas()
c.text(0.12, H - 0.25, "Validation species F1 per epoch (training sites)", ha="left",
       va="center", fontsize=10.5, fontweight="bold")
panels = [("cv3", 3.5), ("cv1", 1.1)]
for fold, y0 in panels:
    a = axes_in(fig, 0.85, y0, 4.3, 2.2)
    style(a)
    a.axvspan(-0.5, 5.5, color=BAND, zorder=0)
    a.set_xlim(-0.5, 30)
    a.set_ylim(0.33, 0.86)
    a.set_yticks([0.4, 0.6, 0.8])
    for yy in (0.4, 0.6, 0.8):
        a.axhline(yy, color=GRID, lw=0.8, zorder=0)
    a.set_ylabel("Species F1 (val)", fontsize=9.5)
    if fold == "cv1":
        a.set_xlabel("Epoch", fontsize=9.5)
    else:
        a.set_xticklabels([])
    a.text(2.5, 0.37, "ViT frozen", ha="center", va="center", fontsize=8.5, color=INK2)
    a.text(29.5, 0.37, fold, ha="right", va="center", fontsize=10.5, fontweight="bold")
    last5 = {}
    for enc, (name, color) in ENC.items():
        for s in (42, 43):
            r = R.get((enc, fold, s))
            if r is None or not r["history"]:
                continue
            e, v = zip(*r["history"])
            a.plot(e, v, color=color, lw=1.6, marker="o", ms=3.5,
                   ls="-" if s == 42 else "--", zorder=3 if enc == "vitb14_pc24" else 2)
            last5.setdefault(name, []).append(dict(r["history"])[5])
    # epoch-5 values at the right of the panel, frozen ViTs only (MiT-b2 is never frozen)
    yy = y0 + 1.75
    c.text(5.3, yy + 0.25, "Epoch 5", ha="left", va="center", fontsize=9, fontweight="bold")
    for name, color in (ENC[k] for k in ("vitb14_pc24", "vitb14_dinov2")):
        vals = last5[name]
        lo, hi = f"{min(vals):.2f}", f"{max(vals):.2f}"
        txt = lo if lo == hi else f"{lo}–{hi}"
        c.text(5.3, yy, name, ha="left", va="center", fontsize=9, color=color, fontweight="bold")
        c.text(5.3, yy - 0.2, txt, ha="left", va="center", fontsize=9, color=INK2)
        yy -= 0.5

h = [Line2D([], [], color=col, lw=1.8) for _, col in ENC.values()]
h += [Line2D([], [], color=INK2, lw=1.4, ls=ls) for ls in ("-", "--")]
fig.legend(h, [n for n, _ in ENC.values()] + ["seed 42", "seed 43"], frameon=False, ncol=5,
           loc="center", bbox_to_anchor=(0.47, 0.47 / H), fontsize=9, handlelength=1.8,
           columnspacing=1.2)
c.text(0.12, 0.17, "MiT-b2 is never frozen, so its epoch-5 value is not listed. Validation tiles are "
       "from training sites: ranks features.", ha="left", va="center",
       fontsize=8, color=INK2)
save(fig, "plantclef3_frozen_features_ppt")
