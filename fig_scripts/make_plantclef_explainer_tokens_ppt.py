"""What the PlantCLEF encoder is, for the approach part of the final talk (2026-12-11);
shown right after the model chart (make_model_overview_ppt.py), which holds the MiT-b2
side of the comparison (features at 1/4 = 1 cm of ground), so there is no MiT-b2 note here.

One chart, in the size and style of the two flow charts (make_final_flow_ppt.py), so it fits
the same picture placeholder:

  upper part   three trainings, each with its data above it: DINOv2 (142 M images, no
               labels) -> PlantCLEF ViT (1.4 M plant photos, 7,806 species) -> our linear
               head on the frozen encoder (10 labelled drone tiles)
  lower band   our adaption in detail: drone tile -> frozen encoder -> 3 cm tokens ->
               linear head -> species map

    python <this file> <output dir>          task 2 wording (10 tiles of the new species)
    python <this file> <output dir> both     wording that holds for both tasks, as a summary
                                             of the method: plantclef0_method_summary_ppt
    python <this file> <output dir> both lean    the same with less text, for a slide the
                                             audience should not have to read: no grey
                                             last line in the model boxes, no "weights"
                                             on the first arrow, short notes in the band
                                             (plantclef0_method_summary_lean_ppt; "lean"
                                             alone: plantclef0_what_is_it_tokens_lean_ppt)

Task 1 (site adaption) trains the same head on the same frozen encoder
(origin/fewshot-site-adoption: scripts/task1_plantclef.py, splits/task1/README.md); its 10
tiles come from one new flight at a held-out site and all six species are known, so only
the two lines in WORDING differ.

No data, no GPU: the chart only holds the text below. Sources:
model     docs/plantclef2024_vit_notes_en.md (ViT-B/14 reg4, 86 M parameters; DINOv2 on
          LVD-142M, then 1.4 M Pl@ntNet single-plant photos of 7,806 species; all six of our
          species are among its classes, checked 2026-10-20)
our head  fewshot_probe.py, scripts/task2_a2_plantclef.py: outputs of 4 ViT blocks on the
          stride-14 token grid (4 x 768 = 3,072 channels), BatchNorm + 1x1 conv to 7 classes
          = 2 x 3,072 + 3,072 x 7 + 7 = 27,655 trained parameters; logits upsampled to pixels
tokens    14 px at 2.34 mm per pixel = 3.3 cm (2.34 mm = the median over the drone tiles,
          DEFAULT_TILE_GSD_MM in datasets/neophyte_dataset.py; the flights range over about
          1.5-3 mm, README 2.1)
"""
import itertools
import math
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, PathPatch,
                                Polygon, Rectangle)
from matplotlib.path import Path

OUT = sys.argv[1]
BOTH, LEAN = "both" in sys.argv[2:], "lean" in sys.argv[2:]
NAME = (("plantclef0_method_summary" if BOTH else "plantclef0_what_is_it_tokens") +
        ("_lean" if LEAN else "") + "_ppt")
# (second line of the tile box, what the head learns)
WORDING = (("labelled, one new flight", "learns to map our 6 species") if BOTH
           else ("new species labelled", "learns to map the new species"))

W, H = 12.8, 5.5          # inches (32.5 x 14.0 cm), as the flow charts
DPI = 300

INK = "#0b0b0b"
INK2 = "#52514e"
PANEL = "#f3f2ee"
DATA = "#e4e3dd"          # data blocks
TILE = "#bdbcb5"
NOTE = "#8a8984"
PC = "#eb6834"            # PlantCLEF, as in the earlier slides
PC_BG = "#fde6dc"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "svg.fonttype": "path"})

B = dict(fontweight="bold")
T, S = 13, 11.5            # first line of a box, second line
G = 0.07                   # gap between an arrow and a box

# The three trainings, left to right: icon and lines of the data block (above), lines of the
# model box (below), label of the arrow that leaves the model box to the right.
STAGES = [
    dict(icon="generic",
         data=[("142 M images", T, B), ("any content", S), ("no labels", S)],
         model=[("Pre-training", T, B), ("DINOv2 ViT-B/14", S, dict(B, color=INK2)),
                ("learns general image features", 10, dict(color=INK2)),
                ("self-supervised, 86 M parameters", 10, dict(color=NOTE))],
         out="weights"),
    dict(icon="plant",
         data=[("1.4 M plant photos", T, B), ("7,806 species", S),
               ("incl. all six of ours", 9.5, dict(color=INK2, style="italic"))],
         model=[("Fine-tuning on plants", T, B), ("PlantCLEF ViT-B/14", S, dict(B, color=PC)),
                ("learns to name the plant in a photo", 10, dict(color=INK2)),
                ("public model, PlantCLEF 2024 challenge", 10, dict(color=NOTE))],
         out="encoder only"),
    dict(icon="tiles",
         data=[("10 drone tiles", T, B), (WORDING[0], S),
               ("+ extra tiles", 9.5, dict(color=INK2, style="italic"))],
         model=[("Our adaption", T, B), ("Frozen encoder + linear head", S, dict(B, color=PC)),
                (WORDING[1], 10, dict(color=INK2)),
                ("only the head is trained", 10, dict(color=NOTE))],
         out=None),
]
# The band: three pictures (title, note) and the two steps between them (name, colour, note)
BAND = [("Drone tile", "≈ 2.3 mm per pixel"),
        ("Grid of tokens", "one per 14 × 14 px ≈ 3 cm of ground"),
        ("Species map", "background or species, per pixel")]
STEPS = [("frozen encoder", PC, "86 M parameters"),
         ("linear head", INK, "trained: 28 k parameters")]
BAND_TITLE = [("Our adaption", T, B), ("from a tile to a map", S)]
if LEAN:
    STAGES[0]["data"].pop(1)                      # "any content"
    STAGES[0]["out"] = ""                         # "weights": the arrow stays, its label goes
    for st in STAGES:
        st["model"].pop(3)                        # the grey last line of every model box
    BAND = [("Drone tile", ""), ("Grid of tokens", "one token ≈ 3 cm of ground"),
            ("Species map", "background + 6 species")]
    BAND_TITLE = [("From a tile to a map", T, B)]
# two plants of the band's tile, in units of the tile: (centre x, centre y, radius x, radius y)
PLANTS = [(0.34, 0.63, 0.22, 0.17), (0.70, 0.29, 0.15, 0.19)]

fig = plt.figure(figsize=(W, H), dpi=DPI)
c = fig.add_axes([0, 0, 1, 1])
c.set_xlim(0, W)
c.set_ylim(0, H)
c.axis("off")
boxes = []                # (name, x, y, w, h, texts) for the fit check


def rect(x, y, w, h, fc, ec="none", lw=1.0, r=0.07, z=1):
    c.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                               fc=fc, ec=ec, lw=lw, zorder=z))


def text(x, y, s, size, ha="center", **kw):
    kw.setdefault("color", INK)
    return c.text(x, y, s, ha=ha, va="center", fontsize=size, zorder=5, **kw)


def lines_at(x, yc, lines, gap=1.38, ha="center"):
    """Lines (text, size, kwargs) centred vertically on yc."""
    hs = [ln[1] * gap / 72 for ln in lines]
    y = yc + sum(hs) / 2
    out = []
    for ln, h in zip(lines, hs):
        out.append(text(x, y - h / 2, ln[0], ln[1], ha=ha, **(ln[2] if len(ln) > 2 else {})))
        y -= h
    return out


def arrow(x0, y0, x1, y1):
    c.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
                                lw=1.7, color=INK2, shrinkA=0, shrinkB=0, zorder=4))


def leaf(x, y, length, width, angle, color):
    """A leaf from its base (x, y), pointing at `angle` degrees."""
    a = math.radians(angle)
    ux, uy, vx, vy = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)

    def p(along, across):
        return (x + along * ux + across * vx, y + along * uy + across * vy)

    c.add_patch(PathPatch(Path([p(0, 0), p(length * 0.45, width), p(length, 0),
                                p(length * 0.45, -width), p(0, 0)],
                               [Path.MOVETO, Path.CURVE3, Path.CURVE3, Path.CURVE3, Path.CURVE3]),
                          fc=color, ec="none", zorder=6))
    c.plot(*zip(p(0, 0), p(length * 0.8, 0)), color="white", lw=0.9, zorder=7)


def photos(xc, yc, kind, w=0.80, h=0.62, d=0.075):
    """A stack of three photos centred on (xc, yc); the front one shows what they hold."""
    x, y = xc - w / 2 - d, yc - h / 2 - d
    for i in (2, 1, 0):
        c.add_patch(Rectangle((x + i * d, y + i * d), w, h, fc="white", ec=INK2, lw=1.0,
                              zorder=5 - i))
    fx, fy = x + w / 2, y + h / 2                 # centre of the front photo
    if kind == "generic":                         # any objects
        c.add_patch(Circle((fx - 0.24, fy), 0.095, fc=NOTE, ec="none", zorder=6))
        c.add_patch(Polygon([(fx - 0.10, fy - 0.09), (fx + 0.10, fy - 0.09), (fx, fy + 0.10)],
                            closed=True, fc=INK2, ec="none", zorder=6))
        c.add_patch(Rectangle((fx + 0.15, fy - 0.085), 0.17, 0.17, fc=TILE, ec="none", zorder=6))
    else:                                         # one plant, close up
        c.plot([fx, fx], [fy - 0.24, fy - 0.10], color=PC, lw=1.6, zorder=6,
               solid_capstyle="round")
        leaf(fx, fy - 0.11, 0.33, 0.20, 40, PC)
        leaf(fx, fy - 0.11, 0.33, 0.20, 140, PC)


def tiles(xc, yc, s=0.15, gap=0.04):
    """Ten labelled tiles, two rows of five, centred on (xc, yc); as in the flow charts."""
    x0, y0 = xc - (5 * s + 4 * gap) / 2, yc - (2 * s + gap) / 2
    for r in range(2):
        for i in range(5):
            c.add_patch(Rectangle((x0 + i * (s + gap), y0 + r * (s + gap)), s, s, fc=INK,
                                  ec="none", zorder=5))


# %% the three trainings: data above, model below
MX, GAP = 0.20, 1.05
CW = (W - 2 * MX - 2 * GAP) / 3
D0, D1 = 4.20, 5.40        # data blocks
M0, M1 = 2.20, 3.60        # model boxes
YM = (M0 + M1) / 2
XI, XT = 0.72, 1.36        # in a data block: centre of the icon, left edge of the text
for k, st in enumerate(STAGES):
    x = MX + k * (CW + GAP)
    rect(x, D0, CW, D1 - D0, DATA, r=0.1)
    if st["icon"] == "tiles":
        tiles(x + XI, (D0 + D1) / 2)
    else:
        photos(x + XI, (D0 + D1) / 2, st["icon"])
    boxes.append((f"data {k + 1}", x + XT - 0.06, D0, CW - XT + 0.06, D1 - D0,
                  lines_at(x + XT, (D0 + D1) / 2, st["data"], ha="left")))
    ours = k == 2                                 # the one step we train
    rect(x, M0, CW, M1 - M0, "white", INK if ours else INK2, 3.2 if ours else 1.4, z=3)
    boxes.append((f"model {k + 1}", x, M0, CW, M1 - M0,
                  lines_at(x + CW / 2, YM, st["model"])))
    arrow(x + CW / 2, D0 - G, x + CW / 2, M1 + G + (0.02 if ours else 0))
    if st["out"] is not None:
        arrow(x + CW + G, YM, x + CW + GAP - G - (0.02 if k == 1 else 0), YM)
    if st["out"]:
        text(x + CW + GAP / 2, YM + 0.17, st["out"], 9.5, color=INK2, style="italic")

# %% the band: our adaption in detail (same title as the third box, no connector)
B0, B1 = 0.12, 1.95
rect(MX, B0, W - 2 * MX, B1 - B0, PANEL, r=0.1)
band = lines_at(MX + 0.25, (B0 + B1) / 2, BAND_TITLE, ha="left")
s = 0.80                                           # side of a picture
YP = B1 - 0.26 - s                                 # lower edge of the pictures
XS = [3.95, 7.50, 11.05]                           # their centres
for xc, (title, note) in zip(XS, BAND):
    band.append(text(xc, YP - 0.19, title, S, **B))
    if note:
        band.append(text(xc, YP - 0.41, note, 9.5, color=INK2))
x = XS[0] - s / 2                                  # 1: the tile, two plants in it
c.add_patch(Rectangle((x, YP), s, s, fc=DATA, ec=INK2, lw=1.0, zorder=4))
for px, py, rx, ry in PLANTS:
    c.add_patch(Ellipse((x + px * s, YP + py * s), 2 * rx * s, 2 * ry * s, fc=NOTE, ec="none",
                        zorder=5))
x, n = XS[1] - s / 2, 6                            # 2: the tokens; those on a plant are filled
c.add_patch(Rectangle((x, YP), s, s, fc=PC_BG, ec="none", zorder=4))
for i, j in itertools.product(range(n), range(n)):
    u, v = (i + 0.5) / n, (j + 0.5) / n
    if any(((u - px) / rx) ** 2 + ((v - py) / ry) ** 2 <= 1 for px, py, rx, ry in PLANTS):
        c.add_patch(Rectangle((x + i * s / n, YP + j * s / n), s / n, s / n, fc=PC, ec="none",
                              zorder=5))
for i in range(n + 1):
    lw = 1.4 if i in (0, n) else 0.7
    c.plot([x + i * s / n] * 2, [YP, YP + s], color=PC, lw=lw, zorder=6, solid_capstyle="butt")
    c.plot([x, x + s], [YP + i * s / n] * 2, color=PC, lw=lw, zorder=6, solid_capstyle="butt")
x = XS[2] - s / 2                                  # 3: the map
c.add_patch(Rectangle((x, YP), s, s, fc="white", ec=INK2, lw=1.0, zorder=4))
for px, py, rx, ry in PLANTS:
    c.add_patch(Ellipse((x + px * s, YP + py * s), 2 * rx * s, 2 * ry * s, fc=INK, ec="none",
                        zorder=5))
for (xa, xb), (name, color, note) in zip(zip(XS, XS[1:]), STEPS):
    arrow(xa + s / 2 + 0.18, YP + s / 2, xb - s / 2 - 0.18, YP + s / 2)
    band.append(text((xa + xb) / 2, YP + s / 2 + 0.19, name, 10.5, color=color, **B))
    band.append(text((xa + xb) / 2, YP + s / 2 - 0.19, note, 9.5, color=NOTE))
boxes.append(("band", MX, B0, W - 2 * MX, B1 - B0, band))


# %% checks and save
def check(pad_in=0.03, inner=0.05):
    """Fail if a text leaves its box or the canvas, or if two texts overlap."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    ext = {id(t): t.get_window_extent(r) for t in c.texts}
    problems = []
    for bname, x, y, w, h, texts in boxes:
        for t in texts:
            b = ext[id(t)]
            if (b.x0 < (x + inner) * DPI or b.x1 > (x + w - inner) * DPI or
                    b.y0 < (y + inner) * DPI or b.y1 > (y + h - inner) * DPI):
                problems.append(f"leaves box {bname}: {t.get_text()!r} "
                                f"({b.width / DPI:.2f} in wide, box {w:.2f})")
    for t in c.texts:
        b = ext[id(t)]
        if b.x0 < 0 or b.y0 < 0 or b.x1 > W * DPI or b.y1 > H * DPI:
            problems.append(f"outside canvas: {t.get_text()!r}")
    pad = pad_in * DPI
    for t1, t2 in itertools.combinations(c.texts, 2):
        b1, b2 = ext[id(t1)], ext[id(t2)]
        if (b1.x0 - pad < b2.x1 and b2.x0 - pad < b1.x1 and
                b1.y0 - pad < b2.y1 and b2.y0 - pad < b1.y1):
            problems.append(f"overlap: {t1.get_text()!r} / {t2.get_text()!r}")
    if problems:
        raise SystemExit(f"{NAME}: layout problems\n  " + "\n  ".join(problems))
    print(f"{NAME}: {len(c.texts)} texts, all inside their boxes, no overlaps")


check()
for e in ("png", "svg"):
    fig.savefig(f"{OUT}/{NAME}.{e}", dpi=DPI, facecolor="white")
plt.close(fig)
print(f"wrote {OUT}/{NAME}.png and .svg  ({W * 2.54:.1f} x {H * 2.54:.1f} cm)")
