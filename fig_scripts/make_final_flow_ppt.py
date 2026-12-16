"""Flow charts of the two tasks of the final talk (2026-12-11), as the final tables run them:
one chart per task, same layout and size, so the two slides can be flipped.

  task 1 (site adaption)     the received model of the fold (all six species) and a linear
                             head on a frozen PlantCLEF encoder, on 10 tiles of one new
                             flight at a held-out site; mean species F1 on the rest of it
  task 2 (species adaption)  a five-species base and the same PlantCLEF head, on 10 tiles of
                             the new species; F1 of the new species on the rest of the flight

The chips are the columns of the tables A1 (fine-tuning: 4) and A2 (PlantCLEF: 3). The
middle block holds the tiles those columns train on, with their counts: the upper row comes
from the training sites, the lower row from the new flight; the scored tiles (the rest of the new flight) are named in the test box.
Replaces make_task2_flow_ppt.py (talk of 2026-12-04: Plain / + Background / + Paste & bg,
DINOv2 control), whose figure is left as it is.

    python <this file> <output dir>

No data, no GPU: the charts only hold the text below. Sources:
task 1  origin/fewshot-site-adoption: docs/fewshot_site_adoption.md, splits/task1/README.md,
        configs/experiment/adapt_site_a1.yaml, scripts/task1_plantclef.py
task 2  origin/main: splits/task2/README.md, configs/experiment/adapt_novel_a1.yaml;
        plantclef2024: docs/plantclef2024_fewshot_results/task2_a2_pc24_2026-12-07.md
"""
import itertools
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = sys.argv[1]

W, H = 12.8, 5.5          # inches (32.5 x 14.0 cm)
DPI = 300

INK = "#0b0b0b"
INK2 = "#52514e"
PANEL = "#f3f2ee"         # the two methods
DATA = "#e4e3dd"          # data blocks
TILE = "#bdbcb5"          # a tile that is not labelled for the adaption
B2 = "#2a78d6"            # MiT-b2, as in the earlier slides
PC = "#eb6834"            # PlantCLEF
NOTE = "#8a8984"

plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "svg.fonttype": "path"})

B = dict(fontweight="bold")
T, S = 13, 11.5            # first line of a box, second line
G = 0.07                   # gap between an arrow and a box

# The middle block, two rows of tile groups: (kind, "..." after the strip, bold part, rest of
# the label). Upper row: the tiles taken from the training sites; lower row: the new flight.
# Counts from the tile lists: splits/task1 (origin/fewshot-site-adoption) and splits/task2
# (origin/main): 200 background-only tiles per fold / base and draw; known-species tiles
# 298-300 (task 1: up to 50 for each of 6 species) and 198-250 (task 2: 5 species).
TASKS = {
    "task1_methods_flow_ppt": dict(
        sites="all 6 species",
        base="received model",
        src_row=[("bg", True, "", "200 tiles, background only"),
                 ("known", True, "", "300 tiles, known species")],
        new_row=[("lab", False, "10 labelled tiles", ""),
                 ("bg", False, "", "10 tiles, background only")],
        test=[("mean species F1", S), ("vs. base (k = 0)", S)]),
    "task2_methods_flow_final_ppt": dict(
        sites="5 known species",
        base="5-species model",
        src_row=[("bg", True, "", "200 tiles, background only"),
                 ("known", True, "", "200\u2013250 tiles, known species")],
        new_row=[("lab", False, "10 labelled tiles", "of the new species")],
        test=[("F1 of the", S), ("new species", S)]),
}
FT_CHIPS = ["10 tiles", "+ Background", "+ Bg & known", "Frozen encoder"]   # table A1
PC_CHIPS = ["10 tiles", "+ Background", "+ Bg & known"]                     # table A2


def draw(name, cfg):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    c = fig.add_axes([0, 0, 1, 1])
    c.set_xlim(0, W)
    c.set_ylim(0, H)
    c.axis("off")
    boxes = []            # (name, x, y, w, h, texts) for the fit check

    def rect(x, y, w, h, fc, ec="none", lw=1.0, r=0.07, z=1):
        c.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                   fc=fc, ec=ec, lw=lw, zorder=z))

    def text(x, y, s, size, ha="center", **kw):
        kw.setdefault("color", INK)
        return c.text(x, y, s, ha=ha, va="center", fontsize=size, zorder=5, **kw)

    def lines_at(xc, yc, lines, gap=1.38, ha="center"):
        """Lines (text, size, kwargs) centred vertically on yc."""
        hs = [ln[1] * gap / 72 for ln in lines]
        y = yc + sum(hs) / 2
        out = []
        for ln, h in zip(lines, hs):
            out.append(text(xc, y - h / 2, ln[0], ln[1], ha=ha, **(ln[2] if len(ln) > 2 else {})))
            y -= h
        return out

    def box(bname, x, y, w, h, lines, fc="white", ec=INK2, lw=1.4):
        rect(x, y, w, h, fc, ec, lw, z=3)
        boxes.append((bname, x, y, w, h, lines_at(x + w / 2, y + h / 2, lines)))

    def tiles(x, y, n, fc, s=0.19, gap=0.045, ec="none", lw=0.0):
        """A row of n square tiles, lower left corner at (x, y); returns the right end."""
        for i in range(n):
            c.add_patch(Rectangle((x + i * (s + gap), y), s, s, fc=fc, ec=ec, lw=lw, zorder=4))
        return x + n * s + (n - 1) * gap

    def arrow(x0, y0, x1, y1, elbow=None):
        """elbow 'hv': horizontal first, then vertical."""
        c.add_patch(FancyArrowPatch(
            (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16, lw=1.7, color=INK2,
            shrinkA=0, shrinkB=0, zorder=4,
            connectionstyle="angle,angleA=0,angleB=90,rad=12" if elbow == "hv" else "arc3"))

    def width(t):
        fig.canvas.draw()
        return t.get_window_extent(fig.canvas.get_renderer()).width / DPI

    # rows, bottom to top: method B, the new flight, method A
    PB0, PB1 = 0.10, 1.85      # panel of the linear head
    F0, F1 = 2.20, 3.30        # the tiles both methods train on, in two rows
    YU, YL = 3.06, 2.48        # its rows: from the training sites, from the new flight
    PA0, PA1 = 3.65, 5.40      # panel of the fine-tuning
    BB0, BB1 = 0.58, 1.70      # boxes of method B (title below them)
    BA0, BA1 = 3.80, 4.92      # boxes of method A (title above them)
    YA, YB, YM = (BA0 + BA1) / 2, (BB0 + BB1) / 2, (F0 + F1) / 2

    # %% data 1: the sites (left): training sites, and the held-out site cut out of them
    SX, SW = 0.10, 2.15
    rect(SX, PB0, SW, PA1 - PB0, DATA, r=0.1)
    xc = SX + SW / 2
    st = lines_at(xc, PA1 - 0.42, [("Training sites", T, B), (cfg["sites"], S)])

    def site(x, y, s=0.12, gap=0.03):
        """One site: a small block of 3 x 2 tiles, lower left corner at (x, y)."""
        for r in range(2):
            tiles(x, y + r * (s + gap), 3, TILE, s, gap)

    CW = 3 * 0.12 + 2 * 0.03                      # width of a site
    for y in (4.20, 3.75, 3.30, 1.38, 0.95, 0.52):    # above and below the held-out site
        for k in range(3):
            site(xc - (3 * CW + 2 * 0.2) / 2 + k * (CW + 0.2), y)
    boxes.append(("sites", SX, PB0, SW, PA1 - PB0, st))

    # # the held-out site: white, with its flights; one flight is the new flight
    HX, HW, H0, H1 = 0.28, 2.12, 1.78, 2.94
    rect(HX, H0, HW, H1 - H0, "white", INK, 1.6, z=3)
    ho = [text(HX + HW / 2, H1 - 0.20, "Held-out site", T, **B)]
    FW = 8 * 0.13 + 7 * 0.035                     # width of a flight
    fx = HX + HW - 0.17 - FW
    for i in range(3):
        tiles(fx, YL - 0.065 - i * 0.25, 8, TILE, 0.13, 0.035)
    c.add_patch(Rectangle((fx - 0.05, YL - 0.115), FW + 0.10, 0.23, fc="none", ec=INK, lw=1.5,
                          zorder=5))
    ho.append(text((HX + fx) / 2, YL - 0.25, "flights", 9.5, color=INK2, style="italic"))
    boxes.append(("held-out site", HX, H0, HW, H1 - H0, ho))

    # %% the two methods: step 1 left, step 2 (the columns of the tables as chips) right
    LX, LW = 2.95, 7.25
    X1, W1 = 3.10, 1.95        # base / encoder
    X2, W2 = 5.52, 4.53        # fine-tune / head
    rect(LX, PA0, LW, PA1 - PA0, PANEL, r=0.1)
    rect(LX, PB0, LW, PB1 - PB0, PANEL, r=0.1)
    boxes.append(("method A", LX, PA0, LW, PA1 - PA0,
                  [text(LX + 0.17, PA1 - 0.24, "Fine-tuning", T, ha="left", **B)]))
    boxes.append(("method B", LX, PB0, LW, PB1 - PB0,
                  [text(LX + 0.17, PB0 + 0.24, "Frozen encoder + linear head", T, ha="left", **B)]))

    box("base", X1, BA0, W1, BA1 - BA0,
        [("1 · Base", T, B), ("U-Net + MiT-b2", S, dict(B, color=B2)),
         (cfg["base"], 10, dict(color=NOTE))])
    box("encoder", X1, BB0, W1, BB1 - BB0,
        [("1 · Encoder", T, B), ("PlantCLEF ViT-B/14", S, dict(B, color=PC)),
         ("pretrained, frozen", 10, dict(color=NOTE))])

    def step2(bname, y0, title, chips, col, size=9, pad=0.07, gap=0.06):
        h0 = BA1 - BA0
        rect(X2, y0, W2, h0, "white", INK, 3.2, z=3)
        boxes.append((bname, X2, y0, W2, h0, [text(X2 + W2 / 2, y0 + h0 - 0.33, title, T, **B)]))
        ts = [text(0, y0 + 0.34, chip, size, color=col, **B) for chip in chips]
        ws = [width(t) + 2 * pad for t in ts]
        x = X2 + (W2 - sum(ws) - gap * (len(ws) - 1)) / 2
        for chip, t, w in zip(chips, ts, ws):
            rect(x, y0 + 0.17, w, 0.34, "white", col, 1.3, r=0.06, z=4)
            t.set_position((x + w / 2, y0 + 0.34))
            boxes.append((f"chip {chip} ({bname})", x, y0 + 0.17, w, 0.34, [t]))
            x += w + gap

    step2("fine-tune", BA0, "2 · Fine-tune", FT_CHIPS, B2)
    step2("head", BB0, "2 · Train the head only", PC_CHIPS, PC)

    arrow(X1 + W1 + G, YA, X2 - G - 0.02, YA)
    arrow(X1 + W1 + G, YB, X2 - G - 0.02, YB)
    # # training sites -> base (the PlantCLEF encoder is pretrained)
    arrow(SX + SW, YA, X1, YA)
    text((SX + SW + LX) / 2, YA + 0.17, "all labels", 9.5, color=INK2, style="italic")

    # %% data 2: the tiles both methods train on (middle). Each row is fed from its source.
    rect(LX, F0, LW, F1 - F0, DATA, r=0.1)
    s, g = 0.105, 0.027
    FILL = {"lab": (INK, "none", 0.0), "bg": ("white", INK2, 0.9), "known": (NOTE, "none", 0.0)}
    COLS = (LX + 0.42, LX + 3.88)      # left edge of the first and the second group of a row
    band = []
    for yc, row in ((YU, cfg["src_row"]), (YL, cfg["new_row"])):
        for x0, (kind, dots, bold, rest) in zip(COLS, row):
            fc, ec, lw = FILL[kind]
            inset = 0.012 if kind == "bg" else 0   # the outline of a hollow tile is drawn inwards
            for i in range(10):
                c.add_patch(Rectangle((x0 + i * (s + g) + inset, yc + 0.03 + inset),
                                      s - 2 * inset, s - 2 * inset, fc=fc, ec=ec, lw=lw, zorder=4))
            if dots:                               # three small dots: there are more of them
                xe = x0 + 10 * s + 9 * g
                c.plot([xe + 0.07 + 0.065 * i for i in range(3)], [yc + 0.045] * 3, ls="none",
                       marker="o", ms=2.2, color=INK2, zorder=4)
            x = x0
            if bold:
                band.append(text(x, yc - 0.12, bold, S, ha="left", **B))
                x += width(band[-1]) + 0.07
            if rest:
                band.append(text(x, yc - 0.12, rest, S, ha="left"))
    c.plot([LX + 0.2, LX + LW - 0.2], [(YU + YL) / 2 - 0.02] * 2, color=INK2, lw=0.8,
           ls=(0, (3, 3)), zorder=4)
    boxes.append(("tiles", LX, F0, LW, F1 - F0, band))
    XV = LX + LW / 2           # both rows go up and down from here
    arrow(XV, F1 + G, XV, BA0 - G - 0.02)       # -> fine-tune
    arrow(XV, F0 - G, XV, BB1 + G + 0.02)       # -> head
    # # the three arrows out of the data column touch both ends, so each source is plain
    arrow(fx + FW + 0.05, YL, LX, YL)           # from the frame of the new flight itself
    arrow(SX + SW, YU, LX, YU)                  # the training sites, above the held-out site
    text((SX + SW + LX) / 2, YU + 0.17, "extra tiles", 9.5, color=INK2, style="italic")

    # %% 3 test
    PX, PW = 10.75, 1.95
    box("test", PX, YM - 0.7, PW, 1.4, [("3 · Test", T, B)] + cfg["test"] +
        [("rest of the new flight", 9.5, dict(color=INK2, style="italic"))])
    arrow(X2 + W2 + G + 0.02, YA, PX + PW / 2, YM + 0.7 + G, elbow="hv")
    arrow(X2 + W2 + G + 0.02, YB, PX + PW / 2, YM - 0.7 - G, elbow="hv")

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
            if bname.startswith("chip") and (x < X2 + inner or x + w > X2 + W2 - inner):
                problems.append(f"{bname} leaves its step ({x:.2f} .. {x + w:.2f})")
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
            raise SystemExit(f"{name}: layout problems\n  " + "\n  ".join(problems))
        print(f"{name}: {len(c.texts)} texts, all inside their boxes, no overlaps")

    check()
    for e in ("png", "svg"):
        fig.savefig(f"{OUT}/{name}.{e}", dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"wrote {OUT}/{name}.png and .svg  ({W * 2.54:.1f} x {H * 2.54:.1f} cm)")


for task_name, task_cfg in TASKS.items():
    draw(task_name, task_cfg)
