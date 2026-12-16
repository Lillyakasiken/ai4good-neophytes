"""Figures for the four few-shot slides and the token-size backup slide, in the style and
size of make_plantclef_figs_ppt.py (16.54 x 15.9 cm picture placeholder, 300 dpi).

    cd <repo root> && python <this file> <repo root> <output dir>

Few-shot scores are read from the per-head .json files of fewshot_probe.py through
scripts/plot_fewshot.py (results/fewshot/cv3_bdavidii and results/fewshot/loso), full-data
test scores from results/cv/512_dev_<encoder>/cv_runs.csv. No GPU, no data files.
Colours as in the October PlantCLEF slides: MiT-b2 blue, PlantCLEF orange, DINOv2 grey.
"""
import os
import sys
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle, FancyArrowPatch

REPO, OUT = sys.argv[1], sys.argv[2]
os.chdir(REPO)
sys.path.insert(0, f"{REPO}/scripts")
import plot_fewshot as pf  # noqa: E402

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
FLIGHT = "#eda100"
BAND = "#f1f0ec"
KNOWN = "#c9c8c2"

plt.rcdefaults()   # plot_fewshot sets its own rcParams on import
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2,
                     "svg.fonttype": "path"})

SPECIES = pf.SPECIES
ENC = {"probe_pc24": ("PlantCLEF ViT", PC), "probe_dinov2": ("DINOv2 ViT", DINO),
       "probe_mit_b2": ("MiT-b2 (ImageNet)", B2)}

# %% data -------------------------------------------------------------------------
df = pf.load(["results/fewshot/cv3_bdavidii", "results/fewshot/loso"])
cv3 = df[(df["fold"] == "cv3")]
rand10 = cv3[(cv3["draw"] == "random") & (cv3["k"] == 10)]
ref = pf.full_data_f1("cv3")                       # per species, full-data MiT-b2 U-Net
full = {e: pd.read_csv(f"results/cv/512_dev_{e}/cv_runs.csv") for e in
        ("mit_b2", "vitb14_pc24", "vitb14_dinov2")}
full_cv3 = {e: d[d["fold"] == "cv3"]["F1-avg-wo0"].mean() for e, d in full.items()}
print("full-data cv3 species F1:", {k: round(v, 3) for k, v in full_cv3.items()})
for m in ENC:
    print(m, "k=10 cv3 mean new-species F1", round(rand10[rand10["method"] == m]["F1"].mean(), 3),
          "n =", (rand10["method"] == m).sum())


# %% helpers (as in make_plantclef_figs_ppt.py) -----------------------------------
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


def box(c, x, y, w, h, text, fc, ec="none", color=INK, fs=10, bold=False, lw=1.2, italic=False):
    c.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                               facecolor=fc, edgecolor=ec, lw=lw))
    c.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
           fontweight="bold" if bold else "normal", style="italic" if italic else "normal")


def arrow(c, x0, y0, x1, y1):
    c.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11,
                                color=INK2, lw=1.2))


# Few words on the figures: the slide bullets and speaker notes carry the explanations.
SHORT = {"probe_pc24": "PlantCLEF", "probe_dinov2": "DINOv2", "probe_mit_b2": "MiT-b2"}
REF_LABEL = "MiT-b2, all labels"


def header(c, y, letter, text=""):
    c.text(0.12, y, letter, ha="left", va="center", fontsize=11.5, fontweight="bold")
    if text:
        c.text(0.42, y, text, ha="left", va="center", fontsize=11)


# %% figure 1: the few-shot setup -------------------------------------------------
fig, c = canvas()
header(c, H - 0.35, "A", "Species")
cw, gap, x0 = 0.97, 0.07, 0.17
y_chip = H - 1.15
for i, sp in enumerate(SPECIES):
    new = sp == "B. davidii"
    xc = x0 + i * (cw + gap)
    box(c, xc, y_chip, cw, 0.42, sp, INK if new else KNOWN, color="white" if new else INK,
        fs=8.5, italic=True, bold=new)
    c.text(xc + cw / 2, y_chip - 0.2, "new" if new else "known", ha="center", va="center",
           fontsize=9.5, color=INK if new else INK2, fontweight="bold" if new else "normal")

header(c, H - 2.05, "B", "Training tiles per head")
xb, wb, yb, hb = 0.17, 6.17, H - 2.8, 0.42
x = xb
for n, col in ((10, INK), (250, KNOWN), (200, GRID)):
    w = wb * n / 460
    c.add_patch(Rectangle((x, yb), w, hb, facecolor=col, edgecolor="white", lw=1))
    x += w
c.text(xb, yb - 0.2, "10 new", ha="left", va="center", fontsize=10, fontweight="bold")
c.text(xb + wb * 135 / 460, yb + hb / 2, "250 known", ha="center", va="center", fontsize=10)
c.text(xb + wb * 360 / 460, yb + hb / 2, "200 background", ha="center", va="center",
       fontsize=10)

header(c, H - 3.7, "C", "Model")
yp, hp = H - 4.75, 0.75
box(c, 0.17, yp, 1.1, hp, "Drone tile", BAND, fs=10.5)
arrow(c, 1.29, yp + hp / 2, 1.52, yp + hp / 2)
box(c, 1.54, yp, 1.55, hp, "Encoder\n(frozen)", "white", ec=INK2, fs=10.5)
arrow(c, 3.11, yp + hp / 2, 3.44, yp + hp / 2)
box(c, 3.46, yp, 1.55, hp, "Linear head\n(trained)", "white", ec=INK, fs=10.5, lw=2,
    bold=True)
arrow(c, 5.03, yp + hp / 2, 5.36, yp + hp / 2)
box(c, 5.38, yp, 0.96, hp, "Mask", BAND, fs=10.5)
for j, (name, col) in enumerate(ENC.values()):
    c.text(1.54 + 1.55 / 2, yp - 0.3 - 0.28 * j, name, ha="center", va="center",
           fontsize=10.5, color=col, fontweight="bold")
save(fig, "fewshot1_setup_ppt")


# %% figure 2: main result, ranking reversed --------------------------------------
fig, c = canvas()
header(c, H - 0.3, "A")
ax_y, ax_h = 3.75, 2.05
a = axes_in(fig, 1.0, ax_y, 3.4, ax_h)
style(a)
for s in ("bottom", "left"):
    a.spines[s].set_visible(False)
a.set_xlim(-0.08, 1.08)
a.set_ylim(0.1, 0.72)
a.set_yticks([])
for yy in (0.2, 0.4, 0.6):
    a.axhline(yy, color=GRID, lw=0.8, zorder=0)
a.set_xticks([0, 1])
a.set_xticklabels(["All labels", "10 tiles"], fontsize=10.5)
a.tick_params(axis="x", length=0)
c.text(0.12, ax_y + ax_h / 2, "F1", ha="left", va="center", fontsize=10.5)
pairs = {"probe_pc24": "vitb14_pc24", "probe_dinov2": "vitb14_dinov2", "probe_mit_b2": "mit_b2"}
right = {m: rand10[rand10["method"] == m]["F1"].mean() for m in pairs}
left = {m: full_cv3[e] for m, e in pairs.items()}
for m, (name, col) in ENC.items():
    a.plot([0, 1], [left[m], right[m]], color=col, lw=2.4, marker="o", ms=6.5, zorder=3)
# left side: DINOv2 and PlantCLEF are 0.03 apart, so nudge their labels
lnudge = {"probe_pc24": 0.022, "probe_dinov2": -0.022, "probe_mit_b2": 0}
for m, (name, col) in ENC.items():
    a.text(-0.06, left[m] + lnudge[m], f"{left[m]:.2f}", ha="right", va="center",
           fontsize=10, color=col)
    yy = ax_y + ax_h * (right[m] - 0.1) / 0.62
    c.text(4.5, yy, f"{right[m]:.2f}  {SHORT[m]}", ha="left", va="center", fontsize=10.5,
           color=col, fontweight="bold")

header(c, 3.1, "B")
b = axes_in(fig, 0.75, 0.75, 5.65, 2.1)
style(b)
b.spines["bottom"].set_visible(False)
width = 0.8 / 3
for j, (m, (name, col)) in enumerate(ENC.items()):
    for i, sp in enumerate(SPECIES):
        f1 = rand10[(rand10["method"] == m) & (rand10["species"] == sp)]["F1"].to_numpy()
        x = i - 0.4 + (j + 0.5) * width
        b.bar(x, f1.mean(), width=width - 0.03, color=col, lw=0)
        b.scatter(np.full(len(f1), x), f1, s=7, color="white", edgecolor=INK2, lw=0.6, zorder=3)
for i, sp in enumerate(SPECIES):
    b.hlines(ref[sp], i - 0.44, i + 0.44, color=INK, lw=1.3, linestyle=(0, (3, 1.6)), zorder=4)
b.set_xticks(range(6))
b.set_xticklabels(SPECIES, fontsize=8.5, style="italic")
b.tick_params(axis="x", length=0)
b.set_xlim(-0.55, 5.55)
b.set_ylim(0, 1.0)
b.set_yticks([0, 0.5, 1.0])
for yy in (0.25, 0.5, 0.75, 1.0):
    b.axhline(yy, color=GRID, lw=0.8, zorder=0)
b.set_ylabel("F1", fontsize=10.5)
h = [Rectangle((0, 0), 1, 1, color=col) for _, col in ENC.values()]
h += [Line2D([], [], color=INK, lw=1.3, linestyle=(0, (3, 1.6)))]
fig.legend(h, list(SHORT.values()) + [REF_LABEL], frameon=False, ncol=4, loc="center",
           bbox_to_anchor=(0.5, 0.22 / H), fontsize=9.5, handlelength=1.5, columnspacing=1.4)
save(fig, "fewshot2_main_result_ppt")


# %% figure 3: features vs protocol, and the k curve ------------------------------
fig, c = canvas()
header(c, H - 0.3, "A", r"$\mathit{B.\,davidii}$, 10 tiles")
bd = cv3[(cv3["draw"] == "random") & (cv3["k"] == 10) & (cv3["species"] == "B. davidii")
         & (cv3["seed"] <= 3)]
v = bd.groupby("method")["F1"].mean()
gx, gy, cwid, chei = 1.6, 3.25, 2.2, 1.0
for j, title in enumerate(("Frozen + linear head", "Fine-tuned U-Net")):
    c.text(gx + (j + 0.5) * cwid, gy + 2 * chei + 0.28, title, ha="center", va="center",
           fontsize=10.5, fontweight="bold")
cells = [(0, 0, "probe_A", B2), (0, 1, "ft_A_r3", B2), (1, 0, "probe_P", PC), (1, 1, "ft_P_r3", PC)]
for row, col, m, colr in cells:
    x, y = gx + col * cwid, gy + (1 - row) * chei
    c.add_patch(Rectangle((x, y), cwid, chei, facecolor=B2_BG if colr == B2 else PC_BG,
                          edgecolor="white", lw=3))
    c.text(x + cwid / 2, y + chei / 2, f"{v.loc[m]:.2f}", ha="center", va="center",
           fontsize=20, fontweight="bold", color=colr)
c.text(gx - 0.15, gy + 1.5 * chei, "MiT-b2", ha="right", va="center", fontsize=11,
       fontweight="bold", color=B2)
c.text(gx - 0.15, gy + 0.5 * chei, "PlantCLEF", ha="right", va="center", fontsize=11,
       fontweight="bold", color=PC)

header(c, 2.85, "B")
kx, ky, kw, kh = 0.85, 0.6, 4.5, 1.95
k = axes_in(fig, kx, ky, kw, kh)
style(k)
ks = [1, 3, 10, 30]
YMAX = 0.75
sw = cv3[(cv3["draw"] == "random") & cv3["method"].isin(["probe_pc24", "probe_dinov2"])]
ref_mean = np.mean(list(ref.values()))
k.axhline(ref_mean, color=INK, lw=1.3, linestyle=(0, (3, 1.6)), zorder=1)
k.text(3.25, ref_mean + 0.045, REF_LABEL, ha="right", va="center", fontsize=9, color=INK)
for m in ("probe_pc24", "probe_dinov2"):
    col = ENC[m][1]
    mean = sw[sw["method"] == m].groupby("k")["F1"].mean().reindex(ks)
    k.plot(range(4), mean.to_numpy(), color=col, lw=2.4, marker="o", ms=6, zorder=3)
    if m == "probe_pc24":
        for i, val in enumerate(mean):
            k.text(i, val + 0.06, f"{val:.2f}", ha="center", va="center", fontsize=9.5,
                   color=col)
    nudge = 0.025 if m == "probe_pc24" else -0.025   # the two end points are 0.07 apart
    c.text(kx + kw + 0.1, ky + kh * (mean.iloc[-1] + nudge) / YMAX, SHORT[m], ha="left", va="center",
           fontsize=10.5, color=col, fontweight="bold")
k.set_xticks(range(4))
k.set_xticklabels([str(x) for x in ks], fontsize=10)
k.set_xlabel("Labelled tiles (k)", fontsize=10)
k.set_xlim(-0.3, 3.3)
k.set_ylim(0, YMAX)
k.set_yticks([0, 0.25, 0.5, 0.75])
for yy in (0.25, 0.5, 0.75):
    k.axhline(yy, color=GRID, lw=0.8, zorder=0)
k.set_ylabel("F1", fontsize=10.5)
save(fig, "fewshot3_features_and_k_ppt")


# %% figure 4: random draw vs single flight, and the teammates' runs on the same flights
# Teammates' numbers (origin/explorer, notebooks/few_shot_site_figures/<species>_finetune.png,
# commit 75f9742): MiT-b2 base on the 5 other species, then fine-tuned with the whole flight's
# labels of the held-out species (+ replay); novel_f1 on flights of other sites that contain
# it (all its tiles + up to 20 other tiles per flight). Not the cv3 test set.
TEAM_FT = {   # per held-out species: training flight -> novel_f1 (read from their figures)
    "A. altissima": {"Aarau_3_1": 0.598, "Dietikon_1_1": 0.202, "Dornach_2_2": 0.641},
    "R. typhina": {"Aarau_1_1": 0.021, "Aarau_2_2": 0.167, "Rueti_1_1": 0.241,
                   "Sion_1_1": 0.122},
    "B. davidii": {"Basel_4_4": 0.103, "Chamoson_1_2": 0.016, "Dietikon_1_2": 0.107,
                   "Dornach_2_1": 0.058},
    "R. japonica": {"Aarau_2_1": 0.894, "Arlesheim_1_1": 0.804, "Dornach_2_1": 0.895,
                    "Rivera_2_1": 0.024},
    "B. orientalis": {"Ardon_1_1": 0.315, "Ardon_3_2": 0.058, "Basel_3_1": 0.493,
                      "Chamoson_1_1": 0.396},
    "S. inaequidens": {"Ardon_1_2": 0.021, "Ardon_2_1": 0.020, "Ardon_3_1": 0.071,
                       "Basel_3_1": 0.128, "Basel_4_2": 0.023},
}   # only flights that are also among our one-flight draws
fig, c = canvas()
p10 = cv3[(cv3["k"] == 10) & (cv3["method"] == "probe_pc24")]
header(c, H - 0.3, "A")
a = axes_in(fig, 1.45, 3.3, 4.85, 2.45)
style(a)
a.spines["left"].set_visible(False)
Y_MEAN = -1.2
REF_LW = 1.5
for i, sp in enumerate(SPECIES):
    yy = len(SPECIES) - 1 - i
    r = p10[(p10["draw"] == "random") & (p10["species"] == sp)]["F1"].to_numpy()
    f = p10[(p10["draw"] == "flight") & (p10["species"] == sp)]["F1"].to_numpy()
    a.scatter(r, np.full(len(r), yy + 0.17), s=12, color=PC, alpha=0.45, lw=0, zorder=2)
    a.scatter(f, np.full(len(f), yy - 0.17), s=12, color=FLIGHT, alpha=0.6, lw=0, zorder=2)
    a.plot([f.mean(), r.mean()], [yy, yy], color=INK2, lw=1.2, zorder=1)
    a.scatter([r.mean()], [yy], s=60, color=PC, zorder=3)
    a.scatter([f.mean()], [yy], s=60, color=FLIGHT, zorder=3)
    a.plot([ref[sp]] * 2, [yy - 0.3, yy + 0.3], color=INK, lw=REF_LW, zorder=1)
mr = p10[p10["draw"] == "random"]["F1"].mean()
mf = p10[p10["draw"] == "flight"]["F1"].mean()
a.plot([mf, mr], [Y_MEAN, Y_MEAN], color=INK2, lw=1.4, zorder=1)
a.scatter([mr], [Y_MEAN], s=90, color=PC, zorder=3)
a.scatter([mf], [Y_MEAN], s=90, color=FLIGHT, zorder=3)
a.text(mf - 0.03, Y_MEAN, f"{mf:.2f}", ha="right", va="center", fontsize=10.5,
       fontweight="bold")
a.text(mr + 0.03, Y_MEAN, f"{mr:.2f}", ha="left", va="center", fontsize=10.5,
       fontweight="bold")
a.axhline(-0.6, color=GRID, lw=0.8)
a.set_yticks([len(SPECIES) - 1 - i for i in range(6)] + [Y_MEAN])
a.set_yticklabels(SPECIES + ["Mean"], fontsize=10)
for t in a.get_yticklabels()[:6]:
    t.set_style("italic")
a.get_yticklabels()[-1].set_fontweight("bold")
a.tick_params(axis="y", length=0)
a.set_xlim(0, 0.95)
a.set_ylim(Y_MEAN - 0.5, len(SPECIES) - 0.4)
a.set_xticks([0, 0.25, 0.5, 0.75])
a.set_xticklabels([])
for xx in (0.25, 0.5, 0.75):
    a.axvline(xx, color=GRID, lw=0.8, zorder=0)
# the reference is a vertical tick in the plot, so it is a vertical tick in the legend too
h = [Line2D([], [], marker="o", ls="", ms=8, color=PC),
     Line2D([], [], marker="o", ls="", ms=8, color=FLIGHT),
     Line2D([], [], marker="|", ls="", ms=14, mew=REF_LW, color=INK)]
fig.legend(h, ["several sites", "one flight", REF_LABEL], frameon=False, ncol=3, loc="center",
           bbox_to_anchor=(3.55 / W, (H - 0.3) / H), fontsize=10, handlelength=1.0,
           columnspacing=1.5)

# panel B: same training flights, PlantCLEF head (10 tiles) vs teammates' MiT-b2 fine-tune
fl10 = p10[p10["draw"] == "flight"]
pairs = []   # (species, flight, ours, theirs); ours = mean over draws of that flight
for sp, d in TEAM_FT.items():
    for fl, theirs in d.items():
        ours = fl10[(fl10["species"] == sp) & (fl10["new_flights"] == fl)]["F1"].mean()
        assert np.isfinite(ours), (sp, fl)
        pairs.append((sp, fl, ours, theirs))
pr = pd.DataFrame(pairs, columns=["species", "flight", "ours", "theirs"])
print("fig4 B per species (ours / theirs / ours higher):")
for sp, g in pr.groupby("species", sort=False):
    print(f"  {sp}: {g.ours.mean():.3f} / {g.theirs.mean():.3f} / {(g.ours > g.theirs).sum()}/{len(g)}")
print(f"  all {len(pr)} flights: {pr.ours.mean():.3f} / {pr.theirs.mean():.3f} / "
      f"{(pr.ours > pr.theirs).sum()}/{len(pr)}")
header(c, 2.95, "B", "Same training flights")
b = axes_in(fig, 1.45, 0.55, 4.85, 2.1)
style(b)
b.spines["left"].set_visible(False)
for i, sp in enumerate(SPECIES):
    yy = len(SPECIES) - 1 - i
    g = pr[pr["species"] == sp]
    b.scatter(g["ours"], np.full(len(g), yy + 0.17), s=12, color=FLIGHT, alpha=0.6, lw=0,
              zorder=2)
    b.scatter(g["theirs"], np.full(len(g), yy - 0.17), s=12, color=B2, alpha=0.45, lw=0,
              zorder=2)
    b.plot([g.ours.mean(), g.theirs.mean()], [yy, yy], color=INK2, lw=1.2, zorder=1)
    b.scatter([g.ours.mean()], [yy], s=60, color=FLIGHT, zorder=3)
    b.scatter([g.theirs.mean()], [yy], s=60, color=B2, zorder=3)
mo, mt = pr.ours.mean(), pr.theirs.mean()
b.plot([mo, mt], [Y_MEAN, Y_MEAN], color=INK2, lw=1.4, zorder=1)
b.scatter([mt], [Y_MEAN], s=90, color=B2, zorder=3)
b.scatter([mo], [Y_MEAN], s=90, color=FLIGHT, zorder=3)
lo, hi = sorted([(mo, FLIGHT), (mt, B2)])
b.text(lo[0] - 0.03, Y_MEAN, f"{lo[0]:.2f}", ha="right", va="center", fontsize=10.5,
       fontweight="bold")
b.text(hi[0] + 0.03, Y_MEAN, f"{hi[0]:.2f}", ha="left", va="center", fontsize=10.5,
       fontweight="bold")
b.axhline(-0.6, color=GRID, lw=0.8)
b.set_yticks([len(SPECIES) - 1 - i for i in range(6)] + [Y_MEAN])
b.set_yticklabels(SPECIES + [f"Mean ({len(pr)} flights)"], fontsize=10)
for t in b.get_yticklabels()[:6]:
    t.set_style("italic")
b.get_yticklabels()[-1].set_fontweight("bold")
b.tick_params(axis="y", length=0)
b.set_xlim(0, 0.95)
b.set_ylim(Y_MEAN - 0.5, len(SPECIES) - 0.4)
b.set_xticks([0, 0.25, 0.5, 0.75])
b.set_xlabel("F1 of the new species", fontsize=10.5)
for xx in (0.25, 0.5, 0.75):
    b.axvline(xx, color=GRID, lw=0.8, zorder=0)
hb = [Line2D([], [], marker="o", ls="", ms=8, color=FLIGHT),
      Line2D([], [], marker="o", ls="", ms=8, color=B2)]
fig.legend(hb, ["PlantCLEF, 10 tiles", "MiT-b2 fine-tune, whole flight"], frameon=False,
           ncol=2, loc="center right", bbox_to_anchor=((W - 0.15) / W, 2.95 / H), fontsize=9.5,
           handlelength=1.0, columnspacing=1.2)
save(fig, "fewshot4_random_vs_flight_ppt")


# %% backup figure: how big is a token on the ground ------------------------------
# Exact version of the October squares, at the finest GSD (2.1 mm/px): 28 x 28 px = 5.9 cm,
# MiT-b2 stage 1 = one vector per 4 x 4 px (7 x 7 here), ViT = one token per 14 x 14 px
# (2 x 2 here). The 1 cm object is a disc of 10 / 2.1 = 4.8 px, at the same place in both.
GSD = 2.1          # mm per pixel
NPX = 28
obj_px = 10 / GSD
cx, cy = 22.0, 22.0  # object centre in pixels (inside the top-right ViT token)

fig, c = canvas()
c.text(0.12, H - 0.25, "Same 28 × 28 pixels (≈ 6 cm × 6 cm at 2.1 mm/px), same 1 cm object",
       ha="left", va="center", fontsize=10.5, fontweight="bold")
s = 2.55
for xc, title, color, bg, step, tok, sub in (
        (1.65, "MiT-b2, stage 1", B2, B2_BG, 4, "1 vector per 4 × 4 px", "= 0.8–1.0 cm"),
        (4.85, "PlantCLEF ViT", PC, PC_BG, 14, "1 token per 14 × 14 px", "= 2.9–3.5 cm")):
    x, y = xc - s / 2, 2.85
    u = s / NPX
    c.text(xc, H - 0.68, title, ha="center", va="center", fontsize=11.5, fontweight="bold",
           color=color)
    c.add_patch(Rectangle((x, y), s, s, facecolor=bg, edgecolor="none"))
    for k_ in range(1, NPX):   # pixel grid
        c.plot([x + k_ * u] * 2, [y, y + s], color="white", lw=0.5)
        c.plot([x, x + s], [y + k_ * u] * 2, color="white", lw=0.5)
    for k_ in range(0, NPX + 1, step):
        c.plot([x + k_ * u] * 2, [y, y + s], color=color, lw=1.3)
        c.plot([x, x + s], [y + k_ * u] * 2, color=color, lw=1.3)
    c.add_patch(Circle((x + cx * u, y + cy * u), obj_px / 2 * u, facecolor=INK,
                       edgecolor="none", zorder=5))
    # the cell / token that contains the object centre, drawn on top in white + black
    i0 = int(cx // step) * step
    for col_, lw_ in ((("white", 3.6), (INK, 1.6)) if step == 14 else ()):
        c.add_patch(Rectangle((x + i0 * u, y + i0 * u), step * u, step * u, facecolor="none",
                              edgecolor=col_, lw=lw_, zorder=6))
    c.text(xc, y - 0.25, tok, ha="center", va="center", fontsize=10.5, fontweight="bold",
           color=color)
    c.text(xc, y - 0.5, sub, ha="center", va="center", fontsize=9.5, color=INK2)
obj_area = np.pi * (obj_px / 2) ** 2
c.text(1.65, 2.1, f"object ≈ {obj_px:.1f} px wide: about one cell", ha="center", va="center",
       fontsize=8.5, color=INK2)
c.text(4.85, 2.1, f"object ≈ {obj_area:.0f} of 196 px = {obj_area / 196:.0%} of a token",
       ha="center", va="center", fontsize=8.5, color=INK2)

c.text(0.12, 1.88, "Arithmetic (GSD 2.1–2.5 mm/px)", ha="left", va="center", fontsize=10,
       fontweight="bold")
lines = ["token side    14 px × 2.1–2.5 mm  = 2.9–3.5 cm   (slide: 3 cm)",
         "MiT-b2 cell    4 px × 2.1–2.5 mm  = 0.8–1.0 cm   (slide: 1 cm)",
         "1 cm disc     π × 0.5² = 0.79 cm²  →  0.79 / 3² = 8.7% ≈ 9%",
         "(1 cm square  1 / 9 = 11%;  with a 3.5 cm token: 6–8%)"]
for i, ln in enumerate(lines):
    c.text(0.17, 1.55 - 0.27 * i, ln, ha="left", va="center", fontsize=9,
           family="DejaVu Sans Mono", color=INK if i < 3 else INK2)
c.text(0.12, 0.2, "Black outline: the ViT token that contains the object. White lines: "
       "pixels.", ha="left", va="center", fontsize=8, color=INK2)
save(fig, "token_size_backup_ppt")
