"""Summary table of task 1, in the form of the species-adaption slide.

Three rows: the received model, and the one fine-tune and one PlantCLEF head with the
highest overall mean (the same choice as table B). F1 is that overall mean species F1.

Existing labelled tiles are labels the method needs from the fold's training sites.
For the received model and the fine-tune that is the training set of the received
model, because the fine-tune starts from it. For the PlantCLEF head it is the
background and known-species tiles, not that full training set. Newly labelled tiles
are the 10 cover tiles of the new flight. The fine-tune's background and known-species
tiles are already inside the received training set, so they are not counted again.

Training time is wall clock on one GPU. The fine-tuning row includes the received
model; the footnote splits the two. PlantCLEF time is the head only, up to the saved
head, so scoring the flight is not included. PlantCLEF pretraining is not included.

    python scripts/plot_task1_table.py
"""
import datetime
import glob
import itertools
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from scripts.plot_task1_cost import dataset_sizes, received_hours
from scripts.task1_results import A1, A2, CELLS, LABEL, collect, group_stat, best_variant

STATUS = 'lightning_logs/queue_2026-12-06_task1/status.txt'
OUT = 'docs'
NEW_TILES = 10

W, H = 12.8, 4.15
DPI = 300
INK = '#0b0b0b'
INK2 = '#52514e'

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})


def fmt_f1(stat):
    mean, std = stat
    return f'{mean:.3f}±{std:.3f}'


def fmt_tiles(n):
    return f'{int(round(n)):,}'


def fmt_time(hours):
    if hours >= 1:
        return f'{hours:.1f} h'
    return f'{hours * 60:.1f} min'


def job_spans(prefix, variant):
    """job -> (start, end) for exit-0 runs. A later start replaces a failed one."""
    pat = re.compile(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})  (START|END)\s+(\S+)')
    suffix = '_' + variant
    starts, done = {}, {}
    with open(STATUS) as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            t = datetime.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')
            job = m.group(3)
            if not (job.startswith(prefix) and job.endswith(suffix)):
                continue
            if m.group(2) == 'START':
                starts[job] = t
            elif job in starts and 'exit 0' in line:
                done[job] = (starts[job], t)
    if len(done) != 60:
        raise RuntimeError(f'{prefix} {variant}: {len(done)} finished runs, expected 60')
    return done


def minutes_between(spans):
    return [(end - start).total_seconds() / 60 for start, end in spans.values()]


def plantclef_train_minutes(variant):
    """Start of the process to the saved head. Scoring happens after the head is saved."""
    out = []
    for job, (start, end) in job_spans('pc_', variant).items():
        m = re.match(rf'pc_(.+)_d([123])_{variant}$', job)
        if not m:
            raise RuntimeError(f'unparsed PlantCLEF job {job}')
        flight, draw = m.group(1), m.group(2)
        hits = glob.glob(f'lightning_logs/pc_np_cv*_adapt_{flight}_a1{variant}_d{draw}/head.pt')
        if len(hits) != 1:
            raise RuntimeError(f'{job}: {len(hits)} head.pt files')
        trained = datetime.datetime.fromtimestamp(os.path.getmtime(hits[0]))
        if not (start <= trained <= end):
            raise RuntimeError(f'{job}: head.pt time {trained} is outside {start} .. {end}')
        out.append((trained - start).total_seconds() / 60)
    return out


def rows():
    scores = collect('lightning_logs/queue_2026-12-06_task1')
    flights = [fl for _, fl in CELLS]
    ft_best = best_variant(scores, 'ft', A1)
    pc_best = best_variant(scores, 'pc', A2)
    if ft_best is None or pc_best is None:
        raise RuntimeError('table B has no winner yet')
    received_f1 = group_stat(scores, 'received', flights, '-')
    ft_f1 = group_stat(scores, 'ft', flights, ft_best)
    pc_f1 = group_stat(scores, 'pc', flights, pc_best)

    received_tiles, adapt_tiles = dataset_sizes()
    existing_pc = adapt_tiles - NEW_TILES
    base_h = received_hours()
    ft_min = minutes_between(job_spans('a1_', ft_best))
    pc_min = plantclef_train_minutes(pc_best)
    base = float(sum(base_h) / len(base_h))
    ft = float(sum(ft_min) / len(ft_min)) / 60
    pc = float(sum(pc_min) / len(pc_min)) / 60

    print(f'received {fmt_f1(received_f1)}  {fmt_tiles(received_tiles)} tiles  {fmt_time(base)}'
          f'  (n={len(base_h)})')
    print(f'ft {ft_best:8} {fmt_f1(ft_f1)}  existing {fmt_tiles(received_tiles)}'
          f'  new {NEW_TILES}  {fmt_time(ft)} on top of the received model'
          f'  (n={len(ft_min)}, mean {ft * 60:.1f} min)')
    print(f'pc {pc_best:8} {fmt_f1(pc_f1)}  existing {existing_pc:.1f}'
          f'  new {NEW_TILES}  {pc * 60:.1f} min head only (n={len(pc_min)})')

    footnote = (f'Training the received model ({fmt_time(base)})'
                f' + fine-tuning ({fmt_time(ft)}).')
    return [
        ['Received model (reference)', fmt_f1(received_f1), fmt_tiles(received_tiles),
         '', fmt_time(base), False],
        [f'Fine-tuning ({LABEL[ft_best]})', fmt_f1(ft_f1), fmt_tiles(received_tiles),
         str(NEW_TILES), fmt_time(base + ft), True],
        [f'PlantCLEF ({LABEL[pc_best]})', fmt_f1(pc_f1), fmt_tiles(existing_pc),
         str(NEW_TILES), fmt_time(pc), False],
    ], footnote


def draw(table, footnote):
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis('off')
    fig.patch.set_facecolor('white')

    # Column anchors. Model is left-aligned; the numbers are centered.
    x_model = 0.42
    centers = [5.15, 7.35, 9.45, 11.45]
    headers = [('F1', '(species mean)'), ('Existing', 'labelled tiles'),
               ('Newly', 'labelled tiles'), ('Training time', '(1 GPU)')]

    y_top, y_mid = 3.72, 2.92
    y_head = 3.32
    y_received = 2.52
    box = (0.28, 0.95, W - 0.56, 1.28)  # x, y, w, h around the two method rows
    y_ft = box[1] + box[3] * 0.72
    y_pc = box[1] + box[3] * 0.30

    ax.plot([0.28, W - 0.28], [y_top, y_top], color=INK, lw=1.6, solid_capstyle='butt')
    ax.plot([0.28, W - 0.28], [y_mid, y_mid], color=INK, lw=0.8, solid_capstyle='butt')
    ax.add_patch(Rectangle((box[0], box[1]), box[2], box[3], fill=False,
                           edgecolor=INK, linewidth=1.3, joinstyle='miter'))

    ax.text(x_model, y_head, 'Model', ha='left', va='center', fontsize=14, color=INK)
    for x, (a, b) in zip(centers, headers):
        ax.text(x, y_head + 0.16, a, ha='center', va='center', fontsize=14, color=INK)
        ax.text(x, y_head - 0.20, b, ha='center', va='center', fontsize=14, color=INK)

    ys = [y_received, y_ft, y_pc]
    for y, row in zip(ys, table):
        name, f1, existing, new, time, mark = row
        ax.text(x_model, y, name, ha='left', va='center', fontsize=15, color=INK)
        for x, value in zip(centers, (f1, existing, new, time)):
            ax.text(x, y, value, ha='center', va='center', fontsize=15, color=INK)
        if mark:
            ax.text(centers[-1] + 0.52, y + 0.12, '1', ha='left', va='center',
                    fontsize=11, color=INK)

    ax.text(0.42, 0.48, f'1  {footnote}', ha='left', va='center', fontsize=12, color=INK2)
    return fig


def check_layout(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = [t for t in fig.axes[0].texts if t.get_visible() and t.get_text()]
    boxes = [(t.get_text(), t.get_window_extent(r)) for t in texts]
    fb = fig.bbox
    problems = []
    for txt, b in boxes:
        if b.x0 < -1 or b.y0 < -1 or b.x1 > fb.x1 + 1 or b.y1 > fb.y1 + 1:
            problems.append(f'outside canvas: {txt!r}')
    pad = 0.02 * DPI
    for (t1, b1), (t2, b2) in itertools.combinations(boxes, 2):
        if (b1.x0 - pad < b2.x1 and b2.x0 - pad < b1.x1 and
                b1.y0 - pad < b2.y1 and b2.y0 - pad < b1.y1):
            problems.append(f'overlap: {t1!r} / {t2!r}')
    if problems:
        raise SystemExit('layout problems\n  ' + '\n  '.join(problems))


def main():
    table, footnote = rows()
    fig = draw(table, footnote)
    check_layout(fig)
    path = os.path.join(OUT, 'task1_table')
    fig.savefig(path + '.png', dpi=DPI, facecolor='white')
    fig.savefig(path + '.pdf', facecolor='white')
    plt.close(fig)
    print(path + '.png')


if __name__ == '__main__':
    main()
