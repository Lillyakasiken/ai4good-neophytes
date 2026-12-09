"""Dataset size and training time of one task 1 run, averaged over the runs.

A received run is one fold's MiT-b2 (the training set of that fold, 30 epochs).
A fine-tune run and a PlantCLEF run are one flight and one draw of + Bg & known:
the 10 cover tiles plus that fold's background and known-species tiles. The number
is the size of that set, not the tiles visited again across epochs or steps.

Training time is wall clock. The received models are timed from the run stamp to
last.ckpt. Fine-tune time is train.py only. PlantCLEF time is the whole
task1_plantclef.py process, which also scores the flight before it exits.
PlantCLEF's own pretraining is not included.

    python scripts/plot_task1_cost.py
"""
import datetime
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)

STATS = '/zfs/ai4good/groups/neophytes/data/Neophytes/stats_imagewise.csv'
OUT = 'docs'
FOLDS = ['cv1', 'cv2', 'cv3', 'cv4', 'cv5']
STATUS = 'lightning_logs/queue_2026-12-06_task1/status.txt'
RECEIVED_LOGS = '/zfs/ai4good/groups/neophytes/lightning_logs'
RECEIVED = {
    'cv1': '20261013_180723.671148_np_cv1_Unet_mit_b2_512_s42',
    'cv2': '20261125_184139.184541_np_cv2_Unet_mit_b2_512_s42',
    'cv3': '20261013_002801.261406_np_cv3_Unet_mit_b2_512_s42',
    'cv4': '20261126_035444.196176_np_cv4_Unet_mit_b2_512_s42',
    'cv5': '20261126_125625.295202_np_cv5_Unet_mit_b2_512_s42',
}
SP = ['B_davidii', 'R_typhina', 'R_japonica', 'B_orientalis', 'S_inaequidens', 'A_altissima']

W, H = 12.8, 5.5
DPI = 300
INK = '#0b0b0b'
INK2 = '#52514e'
GRID = '#e6e5e1'
B2 = '#2a78d6'
PC = '#eb6834'
FS = 16
FS_AX = 13.5

plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK,
                     'axes.edgecolor': INK2, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})


def read_list(name):
    rows = []
    with open(os.path.join('splits/task1', name)) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            rows.append(line.rstrip('\n').split('\t'))
    return rows[1:]


def train_folders(fold):
    n = int(fold[-1])
    cfg = yaml.safe_load(open(f'configs/data/split_cv{n}.yaml'))
    return [os.path.normpath(p) for p in cfg['image_dir']['train']]


def dataset_sizes():
    """Mean tiles in one run: the received training set, and one + Bg & known list."""
    st = pd.read_csv(STATS)
    st['folder'] = st['img_path'].map(lambda p: os.path.normpath(os.path.dirname(os.path.dirname(p))))
    valid = st[['background_px'] + [s + '_px' for s in SP]].sum(axis=1) > 0

    bg_n, known_n = defaultdict(int), defaultdict(int)
    for d, fold, _tile in read_list('background_tiles.txt'):
        bg_n[(fold, int(d))] += 1
    for d, fold, _sp, _tile in read_list('known_species_tiles.txt'):
        known_n[(fold, int(d))] += 1

    received, adapt = [], []
    for fold in FOLDS:
        folders = set(train_folders(fold))
        n_base = int((st['folder'].isin(folders) & valid).sum())
        received.append(n_base)
        for d in (1, 2, 3):
            n = bg_n[(fold, d)] + known_n[(fold, d)] + 10
            if bg_n[(fold, d)] != 200:
                raise RuntimeError(f'{fold} draw {d}: {bg_n[(fold, d)]} background tiles')
            adapt.append(n)  # same list size for every flight of this fold and draw
    return float(np.mean(received)), float(np.mean(adapt))


def received_hours():
    """Wall time of each received model, from its run stamp to last.ckpt."""
    out = []
    for run in RECEIVED.values():
        stamp = re.match(r'(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})', run)
        start = datetime.datetime(*[int(x) for x in stamp.groups()])
        last = os.path.getmtime(os.path.join(RECEIVED_LOGS, run, 'checkpoints', 'last.ckpt'))
        end = datetime.datetime.fromtimestamp(last)
        out.append((end - start).total_seconds() / 3600)
    return out


def adapt_minutes(prefix):
    """START to END from the queue log. prefix is a1_ or pc_, variant bgknown."""
    pat = re.compile(r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})  (START|END)\s+(\S+)')
    starts, out = {}, []
    with open(STATUS) as f:
        for line in f:
            m = pat.search(line)
            if not m:
                continue
            t = datetime.datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')
            job = m.group(3)
            if not (job.startswith(prefix) and job.endswith('_bgknown')):
                continue
            if m.group(2) == 'START':
                starts[job] = t
            elif job in starts and 'exit 0' in line:
                out.append((t - starts[job]).total_seconds() / 60)
    if not out:
        raise RuntimeError(f'no finished {prefix} bgknown runs in {STATUS}')
    return out


def fmt_tiles(n):
    return f'{int(round(n)):,}'


def fmt_time(hours):
    if hours >= 1:
        return f'{hours:.1f} h'
    return f'{hours * 60:.1f} min'


def panel(fig, rect, title, values, texts, colors, ylabels, xmax):
    ax = fig.add_axes(rect)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ys = list(range(len(values) - 1, -1, -1))
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.6, len(values) - 0.4)
    ax.set_yticks(ys)
    if ylabels:
        ax.set_yticklabels(ylabels, fontsize=FS)
    else:
        ax.tick_params(labelleft=False)
    ax.tick_params(axis='y', length=0, pad=8)
    ax.tick_params(axis='x', labelsize=FS_AX, length=4)
    ax.set_xlabel(title, fontsize=FS_AX, labelpad=8)
    ax.barh(ys, values, height=0.55, color=colors, zorder=3)
    ax.grid(axis='x', color=GRID, lw=1.0, zorder=0)
    ax.set_axisbelow(True)
    for y, value, text in zip(ys, values, texts):
        ax.text(value + xmax * 0.02, y, text, va='center', ha='left',
                fontsize=FS, fontweight='bold', color=INK, clip_on=False)
    return ax


def main():
    received_tiles, adapt_tiles = dataset_sizes()
    base_h = received_hours()
    ft_min = adapt_minutes('a1_')
    pc_min = adapt_minutes('pc_')
    hours = [float(np.mean(base_h)), float(np.mean(ft_min)) / 60, float(np.mean(pc_min)) / 60]
    tiles = [received_tiles, adapt_tiles, adapt_tiles]
    print(f'received dataset {received_tiles:.0f} tiles, {np.mean(base_h):.2f} h (n={len(base_h)})')
    print(f'fine-tune dataset {adapt_tiles:.0f} tiles, {np.mean(ft_min):.1f} min (n={len(ft_min)})')
    print(f'PlantCLEF dataset {adapt_tiles:.0f} tiles, {np.mean(pc_min):.1f} min (n={len(pc_min)})')

    names = ['Received model', 'Site fine-tune\n+ Bg & known', 'PlantCLEF head\n+ Bg & known']
    colors = [INK, B2, PC]
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.patch.set_facecolor('white')
    panel(fig, [0.22, 0.20, 0.32, 0.68], 'Dataset size (tiles)',
          tiles, [fmt_tiles(v) for v in tiles], colors, names, max(tiles) * 1.38)
    ax = panel(fig, [0.62, 0.20, 0.32, 0.68], 'Training time',
               hours, [fmt_time(v) for v in hours], colors, [], max(hours) * 1.38)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _p: f'{v:.0f} h' if v else '0'))

    fig.text(0.22, 0.94,
             'Mean per run. PlantCLEF time includes scoring the flight.',
             fontsize=FS_AX, color=INK2, ha='left', va='center')

    path = os.path.join(OUT, 'task1_cost')
    fig.savefig(path + '.png', dpi=DPI, facecolor='white')
    fig.savefig(path + '.pdf', facecolor='white')
    plt.close(fig)
    print(path + '.png')


if __name__ == '__main__':
    main()
