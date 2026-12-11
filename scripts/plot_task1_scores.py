"""Score figures of task 1 (site adaption), in the grammar of the task 2 result slides.

The received model is one vertical line. Each method is a dot, and the stem between
them is the gap. Small dots are the flights (or, on the ablation, the draws). The
large dot is their mean.

    python scripts/plot_task1_scores.py

Reads the scored F1 the same way as scripts/task1_results.py. A draw counts only when
all 20 flights have it. All three draws are complete, so each mean uses every draw.
The per-fold figure uses each flight's mean of its three draws.

  docs/task1_scores_ablation.png       one row per variant, x = mean species F1
  docs/task1_scores_vs_received.png    one row per fold, x = F1 minus the received model,
                                       for the best variant of each method
"""
import itertools
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from scripts.task1_results import A1, A2, CELLS, DRAWS, LABEL, collect, flight_mean

QUEUE = 'lightning_logs/queue_2026-12-06_task1'
OUT = 'docs'

W, H = 12.8, 5.5
DPI = 300

INK = '#0b0b0b'
INK2 = '#52514e'
GRID = '#e6e5e1'
RULE = '#bdbcb5'
B2 = '#2a78d6'
PC = '#eb6834'

FS = 16
FS_AX = 13.5

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})


def canvas():
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    fig.patch.set_facecolor('white')
    return fig, ax


def axes_in(fig, x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def all_texts(fig):
    out = []
    for a in fig.axes:
        out += list(a.texts)
        if a.axison:
            out += list(a.get_xticklabels()) + list(a.get_yticklabels())
            out += [a.xaxis.label, a.yaxis.label]
    for lg in fig.legends:
        out += lg.get_texts()
    return [t for t in out if t.get_visible() and t.get_text()]


def check_layout(fig, name, pad_in=0.03):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pad = pad_in * DPI
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in all_texts(fig)]
    fb = fig.bbox
    problems = []
    for txt, b in boxes:
        if b.x0 < -1 or b.y0 < -1 or b.x1 > fb.x1 + 1 or b.y1 > fb.y1 + 1:
            problems.append(f'outside canvas: {txt!r}')
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        if (b1.x0 - pad < b2.x1 and b2.x0 - pad < b1.x1 and
                b1.y0 - pad < b2.y1 and b2.y0 - pad < b1.y1):
            problems.append(f'overlap: {t1!r} / {t2!r}')
    if problems:
        raise SystemExit(f'{name}: layout problems\n  ' + '\n  '.join(problems))


def save(fig, name):
    check_layout(fig, name)
    path = os.path.join(OUT, name)
    fig.savefig(path + '.png', dpi=DPI, facecolor='white')
    fig.savefig(path + '.pdf', facecolor='white')
    plt.close(fig)
    print(path + '.png')


def row_axes(fig, x, y, w, h, xlim, ylim, grid, ticks, ticklabels, ref):
    a = axes_in(fig, x, y, w, h)
    for s in ('top', 'right', 'left'):
        a.spines[s].set_visible(False)
    a.set_yticks([])
    a.set_xlim(*xlim)
    a.set_ylim(*ylim)
    a.set_xticks(ticks)
    a.set_xticklabels(ticklabels)
    a.tick_params(labelsize=FS_AX, length=4)
    a.spines['bottom'].set_bounds(grid[0], grid[-1])
    for t in grid:
        if abs(t - ref) > 0.03:
            a.axvline(t, color=GRID, lw=1.0, zorder=0)
    a.axvline(ref, color=INK, lw=3.6, zorder=2)
    return a


def lollipop(a, ref, y, values, color, big=False):
    """Stem from the reference to the mean. `values` are the small dots."""
    values = np.asarray(values, dtype=float)
    m = float(values.mean())
    a.plot([ref, m], [y, y], color=color, lw=4.2 if big else 3.2, alpha=0.38, zorder=3,
           solid_capstyle='butt')
    a.scatter(list(values), [y] * len(values), s=26, color=color, alpha=0.55, lw=0, zorder=4)
    a.scatter([m], [y], s=300 if big else 170, color=color, edgecolor='white', lw=1.4, zorder=5)
    return m


def y_in(ax_y, ax_h, ylim, v):
    return ax_y + ax_h * (v - ylim[0]) / (ylim[1] - ylim[0])


def x_in(ax_x, ax_w, xlim, v):
    return ax_x + ax_w * (v - xlim[0]) / (xlim[1] - xlim[0])


def row_line(a, ax_x, ax_w, y, x0_in=None, color=GRID, lw=1.0, gap=None):
    """Horizontal rule. Starts at the plot edge unless x0_in is set. `gap` is an
    (x0, x1) interval in data coordinates left undrawn, so a label can sit on the row."""
    lo, hi = a.get_xlim()
    x0 = lo if x0_in is None else lo + (x0_in - ax_x) / ax_w * (hi - lo)
    spans = [(x0, hi)] if gap is None else [(x0, gap[0]), (gap[1], hi)]
    for left, right in spans:
        if right - left < 0.005:
            continue
        a.plot([left, right], [y, y], color=color, lw=lw, zorder=0.5, clip_on=False,
               solid_capstyle='butt')


def signed(value):
    return f'{value:+.2f}'.replace('-', '−')


def flights_of(fold=None):
    return [fl for fd, fl in CELLS if fold is None or fd == fold]


def draw_means(scores, kind, variant, flights):
    """One number per draw that every flight has. Incomplete draws are left out."""
    out = []
    for d in DRAWS:
        vals = [scores.get((kind, fl, variant, d)) for fl in flights]
        if any(v is None for v in vals):
            continue
        out.append(float(np.mean(vals)))
    if not out:
        raise RuntimeError(f'no complete draw for {kind} {variant}')
    return np.asarray(out)


def flight_delta(scores, kind, variant, fl):
    got, n = flight_mean(scores, kind, fl, variant)
    base, nb = flight_mean(scores, 'received', fl, '-')
    if not n or not nb:
        raise RuntimeError(f'no paired score for {kind} {variant} {fl}')
    return got - base


def best_of(means, variants):
    """Highest mean. A tie keeps the earlier variant, as in the tables."""
    return max(variants, key=lambda v: (means[v], -variants.index(v)))


def main():
    scores = collect(QUEUE)
    flights = flights_of()
    folds = list(dict.fromkeys(fd for fd, _ in CELLS))
    ft_draws = {v: draw_means(scores, 'ft', v, flights) for v in A1}
    pc_draws = {v: draw_means(scores, 'pc', v, flights) for v in A2}
    received = draw_means(scores, 'received', '-', flights)
    ref = float(received.mean())
    ft_best = best_of({v: float(ft_draws[v].mean()) for v in A1}, A1)
    pc_best = best_of({v: float(pc_draws[v].mean()) for v in A2}, A2)
    print(f'received {ref:.3f}')
    for v in A1:
        print(f'ft {v:8} {ft_draws[v].mean():.3f}  draws {len(ft_draws[v])}'
              + ('  best' if v == ft_best else ''))
    for v in A2:
        print(f'pc {v:8} {pc_draws[v].mean():.3f}  draws {len(pc_draws[v])}'
              + ('  best' if v == pc_best else ''))

    ablation(received, ft_draws, pc_draws, ft_best, pc_best)
    versus(scores, folds, ft_best, pc_best)


def ablation(received, ft_draws, pc_draws, ft_best, pc_best):
    """The columns of the two tables: mean species F1, one row per variant."""
    fig, c = canvas()
    ref = float(received.mean())
    groups = [('Fine-tuning', B2, 'ft', ft_draws, A1, ft_best),
              ('PlantCLEF head', PC, 'pc', pc_draws, A2, pc_best)]
    xlim = (0.08, 0.88)
    grid = [0.2, 0.4, 0.6, 0.8]
    ylim = (-0.7, 9.0)
    ax_x, ax_y, ax_w, ax_h = 3.2, 0.95, 9.3, 3.85
    a = row_axes(fig, ax_x, ax_y, ax_w, ax_h, xlim, ylim, grid, grid,
                 ['0.2', '0.4', '0.6', '0.8'], ref)
    a.set_xlabel('Mean species F1, mean of the flights', fontsize=FS_AX)
    a.xaxis.set_label_coords((x_in(ax_x, ax_w, xlim, 0.48) - ax_x) / ax_w, -0.135)
    c.text(x_in(ax_x, ax_w, xlim, ref), ax_y + ax_h + 0.28, f'Received model  {ref:.2f}',
           ha='center', va='center', fontsize=FS, fontweight='bold')

    x_lab = 0.3
    y = 8.35
    for name, color, _kind, draws, variants, best in groups:
        c.scatter([x_lab + 0.1], [y_in(ax_y, ax_h, ylim, y)], s=170, color=color, zorder=5)
        c.text(x_lab + 0.32, y_in(ax_y, ax_h, ylim, y), name, ha='left', va='center',
               fontsize=FS, fontweight='bold')
        y -= 1.0
        for v in variants:
            chosen = v == best
            label_x = float(draws[v].min()) - 0.04
            # The score sits on this row. Leave a gap so the rule does not cross it.
            gap = (label_x - 0.055, label_x + 0.012) if chosen else None
            row_line(a, ax_x, ax_w, y, gap=gap)
            m = lollipop(a, ref, y, draws[v], color, big=chosen)
            if chosen:
                a.text(label_x, y, f'{m:.2f}', ha='right', va='center',
                       fontsize=FS, fontweight='bold', clip_on=False, zorder=6)
            c.text(x_lab + 0.32, y_in(ax_y, ax_h, ylim, y), LABEL[v], ha='left', va='center',
                   fontsize=FS - 1.5, color=INK if chosen else INK2)
            y -= 1.0
        y -= 0.5
    save(fig, 'task1_scores_ablation')


def versus(scores, folds, ft_best, pc_best):
    """Best variant of each method, against that flight's received score."""
    fig, c = canvas()
    series = (('ft', ft_best, B2), ('pc', pc_best, PC))
    by_fold = {}
    for kind, variant, _color in series:
        by_fold[kind] = []
        for fold in folds:
            deltas = [flight_delta(scores, kind, variant, fl) for fl in flights_of(fold)]
            by_fold[kind].append(np.asarray(deltas))
    n = len(folds)
    y_mean, off = -1.45, 0.22
    ylim = (y_mean - 0.7, n - 0.4)
    xlim = (-0.64, 0.14)
    grid = [-0.6, -0.4, -0.2, 0.0]
    ax_x, ax_y, ax_w, ax_h = 3.2, 0.95, 9.3, 3.85
    a = row_axes(fig, ax_x, ax_y, ax_w, ax_h, xlim, ylim, grid, [-0.4, -0.2, 0.0],
                 ['−0.4', '−0.2', '0'], 0.0)
    a.set_xlabel('Difference in F1 to the received model', fontsize=FS_AX)
    a.xaxis.set_label_coords((x_in(ax_x, ax_w, xlim, -0.25) - ax_x) / ax_w, -0.135)

    x_lab = 0.3
    top = ax_y + ax_h + 0.28
    c.text(x_in(ax_x, ax_w, xlim, 0.0), top, 'Received model', ha='center', va='center',
           fontsize=FS, fontweight='bold')
    fig.legend([Line2D([], [], marker='o', ls='', ms=13, color=B2),
                Line2D([], [], marker='o', ls='', ms=13, color=PC)],
               ['Fine-tuning', 'PlantCLEF head'], frameon=False, ncol=2, loc='center left',
               bbox_to_anchor=((ax_x - 0.15) / W, top / H), fontsize=FS, handlelength=1.0,
               handletextpad=0.3, columnspacing=1.8)

    for i, fold in enumerate(folds):
        y = n - 1 - i
        for (kind, _variant, color), sign in zip(series, (off, -off)):
            lollipop(a, 0.0, y + sign, by_fold[kind][i], color)
        if i < n - 1:
            row_line(a, ax_x, ax_w, y - 0.5, x_lab)
    row_line(a, ax_x, ax_w, -0.62, x_lab, color=RULE, lw=1.3)

    for i, fold in enumerate(folds):
        c.text(x_lab, y_in(ax_y, ax_h, ylim, n - 1 - i), fold, ha='left', va='center', fontsize=FS)
    c.text(x_lab, y_in(ax_y, ax_h, ylim, y_mean), 'Mean of folds', ha='left', va='center',
           fontsize=FS, fontweight='bold')
    for (kind, _variant, color), sign in zip(series, (0.28, -0.28)):
        fold_means = np.asarray([d.mean() for d in by_fold[kind]])
        m = lollipop(a, 0.0, y_mean + sign, fold_means, color, big=True)
        a.text(float(fold_means.min()) - 0.012, y_mean + sign, signed(m),
               ha='right', va='center', fontsize=FS, fontweight='bold', clip_on=False)
    save(fig, 'task1_scores_vs_received')


if __name__ == '__main__':
    main()
