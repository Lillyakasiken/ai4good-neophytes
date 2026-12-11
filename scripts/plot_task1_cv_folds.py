"""Site-by-fold map of task 1: which sites train each received model, which are held out.

Reads the fold membership from configs/data/neophytes_names_colors.yaml and checks it
against the one flight per held-out site in splits/task1/make_tile_lists.py. The flight
named in a held-out cell is that new flight (10 tiles adapt, the rest of the flight is
the test). Run from anywhere:

    python scripts/plot_task1_cv_folds.py
"""
import os
import re

import matplotlib.pyplot as plt
import yaml
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# One flight per held-out site, same order as cv_folds and as CELLS in make_tile_lists.py.
FLIGHTS = {
    'cv1': ['Arlesheim_1_1', 'Dietikon_1_2', 'Basel_3_1', 'Aarau_1_1'],
    'cv2': ['Aarau_3_1', 'Olten_1_2', 'Aarau_2_2', 'Ardon_3_1'],
    'cv3': ['Dornach_1_1', 'Rivera_1_1', 'Basel_2_3', 'Waltenschwil_1_1'],
    'cv4': ['Sion_1_1', 'Rivera_2_2', 'Dornach_2_2', 'Ardon_1_2'],
    'cv5': ['Chamoson_1_1', 'Ardon_2_1', 'Basel_4_3', 'Rueti_1_1'],
}

# Palette sampled from the task 1 protocol figure: warm gray panels, dusty blue pills.
BG = '#f7f6f3'
TRAIN = '#e4e3de'
TRAIN_EDGE = '#d4d3cd'
HOLD = '#d3e6f6'
HOLD_EDGE = '#6792c7'
HOLD_TEXT = '#1a4c7c'
INK = '#1c1c1c'
MUTED = '#6e6d67'

ROW_H = 0.30
ROW_GAP = 0.045
GROUP_GAP = 0.13
COL_W = 1.78
COL_GAP = 0.14
COL_EDGE = '#b0afa8'
RADIUS = 0.055
# Per held-out site: 3 draws, and for each draw 4 fine-tunes plus 3 PlantCLEF heads.
# Received scoring is not a training run. See scripts/queues/queue_2026-12-06_task1.sh.
DRAWS = 3
TRAININGS = 4 + 3
RUNS_PER_SITE = DRAWS * TRAININGS
RUNS_PER_FOLD = 4 * RUNS_PER_SITE

INTER = '/usr/share/fonts/opentype/inter/Inter-{}.otf'
FONT = {w: fm.FontProperties(fname=INTER.format(w))
        for w in ('Regular', 'Medium', 'SemiBold', 'Bold')}


def site_of(flight):
    return re.sub(r'_\d+$', '', flight)


def load_folds():
    """[(fold, [(site, flight), ...])] in the yaml's order, checked against FLIGHTS."""
    with open(os.path.join(ROOT, 'configs/data/neophytes_names_colors.yaml')) as f:
        cv = yaml.safe_load(f)['cv_folds']
    if list(cv) != list(FLIGHTS):
        raise SystemExit(f'fold order drifted: yaml {list(cv)} vs flights {list(FLIGHTS)}')
    groups = []
    for fold, sites in cv.items():
        flights = FLIGHTS[fold]
        got = [site_of(fl) for fl in flights]
        if got != list(sites):
            raise SystemExit(f'{fold}: flights {got} do not match cv_folds {list(sites)}')
        groups.append((fold, list(zip(sites, flights))))
    return groups


def rbox(ax, x, y, w, h, face, edge, lw, r=RADIUS, z=1):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}',
        facecolor=face, edgecolor=edge, linewidth=lw,
        joinstyle='round', zorder=z, clip_on=False))


def text(ax, x, y, s, font, size, color, ha='center', va='center', z=3, rotation=0):
    ax.text(x, y, s, fontproperties=FONT[font], fontsize=size, color=color,
            ha=ha, va=va, rotation=rotation, zorder=z, clip_on=False)


def draw(groups):
    folds = [fold for fold, _ in groups]
    n_col = len(folds)
    grid_x = 0.42
    grid_w = n_col * COL_W + (n_col - 1) * COL_GAP

    # Top of the figure, content grows downward. y is the top of each band.
    y = 0
    title_y = y
    y -= 0.46
    header_y = y
    y -= 0.46
    row_tops = []
    for g, (_, rows) in enumerate(groups):
        if g:
            y -= GROUP_GAP
        for _ in rows:
            row_tops.append(y)
            y -= ROW_H + ROW_GAP
        y += ROW_GAP
    matrix_bottom = y
    y -= 0.18
    runs_y = y
    y -= 0.20
    runs_label_y = y
    y -= 0.46
    xlabel_y = y
    y -= 0.28
    legend_y = y
    bottom = legend_y - 0.20 - 0.28
    width = grid_x + grid_w + 0.42
    height = -bottom

    fig, ax = plt.subplots(figsize=(width, height), dpi=200)
    fig.patch.set_facecolor(BG)
    ax.set_xlim(0, width)
    ax.set_ylim(bottom, 0)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_position([0, 0, 1, 1])

    text(ax, 0.42, title_y, 'Site folds', 'Bold', 16, INK, ha='left', va='top')

    # One border per fold: the column header, every site, and the run count under it.
    pad_x, pad_top, pad_bot = 0.03, 0.07, 0.08
    frame_top = header_y + pad_top
    frame_bot = runs_label_y - 0.14 - pad_bot
    for j in range(n_col):
        x = grid_x + j * (COL_W + COL_GAP)
        rbox(ax, x - pad_x, frame_bot, COL_W + 2 * pad_x, frame_top - frame_bot,
             'none', COL_EDGE, 1.15, r=0.08, z=0)
        text(ax, x + COL_W / 2, header_y, folds[j], 'SemiBold', 12, INK, va='top')
        text(ax, x + COL_W / 2, header_y - 0.24, '4 held out', 'Regular', 8, HOLD_EDGE, va='top')

    k = 0
    for _, rows in groups:
        for _site, flight in rows:
            top = row_tops[k]
            cell_y = top - ROW_H
            for j, fold in enumerate(folds):
                x = grid_x + j * (COL_W + COL_GAP)
                held = fold == groups[k // 4][0]
                if held:
                    rbox(ax, x, cell_y, COL_W, ROW_H, HOLD, HOLD_EDGE, 1.15, z=2)
                    text(ax, x + COL_W / 2, cell_y + ROW_H / 2, flight, 'SemiBold', 8, HOLD_TEXT)
                else:
                    rbox(ax, x, cell_y, COL_W, ROW_H, TRAIN, TRAIN_EDGE, 0.6, z=1)
                    text(ax, x + COL_W / 2, cell_y + ROW_H / 2, flight, 'SemiBold', 8, INK)
            k += 1

    for j in range(n_col):
        x = grid_x + j * (COL_W + COL_GAP) + COL_W / 2
        text(ax, x, runs_y, str(RUNS_PER_FOLD), 'SemiBold', 12, INK, va='top')
        text(ax, x, runs_label_y, 'runs', 'Regular', 8, MUTED, va='top')

    text(ax, grid_x + grid_w / 2, xlabel_y, 'Fold', 'Medium', 11, INK, va='top')

    # Legend chips, same shapes as the cells.
    chip_w, chip_h = 0.34, 0.20
    lx = 0.42
    cy = legend_y - chip_h
    rbox(ax, lx, cy, chip_w, chip_h, TRAIN, TRAIN_EDGE, 0.6, r=0.04, z=2)
    text(ax, lx + chip_w + 0.10, cy + chip_h / 2, 'Training site', 'Medium', 9, INK, ha='left')
    lx2 = lx + 1.85
    rbox(ax, lx2, cy, chip_w, chip_h, HOLD, HOLD_EDGE, 1.15, r=0.04, z=2)
    text(ax, lx2 + chip_w + 0.10, cy + chip_h / 2, 'Held-out site, the new flight', 'Medium', 9, INK, ha='left')

    return fig, matrix_bottom


def main():
    fig, _ = draw(load_folds())
    out = os.path.join(ROOT, 'docs', 'task1_cv_folds')
    fig.savefig(out + '.png', dpi=200, facecolor=fig.get_facecolor())
    fig.savefig(out + '.pdf', facecolor=fig.get_facecolor())
    plt.close(fig)
    print(out + '.png')
    print(out + '.pdf')


if __name__ == '__main__':
    main()
