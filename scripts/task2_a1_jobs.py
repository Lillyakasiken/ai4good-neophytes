"""Jobs of the task 2 A1 table (fine-tuning ablation) from the tile lists in splits/task2/.

Reads draws_k10.txt, background_tiles.txt and known_species_tiles.txt (written by
splits/task2/make_tile_lists.py, see splits/task2/README.md) and writes, into OUT:
  tiles/<species>_<flight>_d<d>_<variant>.txt   the exact training tiles of one run
  excl/<flight>_d<d>.txt                         the flight's cover draw (left out of scoring)
  jobs.tsv                                       one line per job (received scoring, then runs)

Variants: k10 (the 10 tiles), bg (+ 200 background-only), bgknown (+ 50 per known species),
frz (bgknown, encoder frozen). Steps of a cell and draw, for every variant: 30 x ceil(n / 8)
with n = the bgknown set (Lilly's 30 epochs at batch 8; checked against her heads).
Received: the received model of the course fold that holds the site out (cv3 for the cv3
cells; R. typhina grows at no cv3 test site, so its cells take cv1, cv2, cv4, cv5).

    python scripts/task2_a1_jobs.py --out lightning_logs/queue_2026-12-06_task2_a1
    python scripts/task2_a1_jobs.py --out x --dry_run      # checks and counts only, writes nothing
"""
import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict

import yaml

SPLITS = 'splits/task2'
LILLY = '/zfs/ai4good/groups/neophytes/zhixuan_li/ai4good-neophytes/results/fewshot/adapt/cv3_pc24_k10'
VARIANTS = ['k10', 'bg', 'bgknown', 'frz']
# # received models (seed 42) per course fold; each must be in this worktree's lightning_logs
RECEIVED = {'cv1': '20261013_180723.671148_np_cv1_Unet_mit_b2_512_s42',
            'cv2': '20261125_184139.184541_np_cv2_Unet_mit_b2_512_s42',
            'cv3': '20261013_002801.261406_np_cv3_Unet_mit_b2_512_s42',
            'cv4': '20261126_035444.196176_np_cv4_Unet_mit_b2_512_s42',
            'cv5': '20261126_125625.295202_np_cv5_Unet_mit_b2_512_s42'}


def read(name):
    with open(os.path.join(SPLITS, name)) as f:
        lines = [l.rstrip('\n').split('\t') for l in f if not l.startswith('#') and l.strip()]
    return lines[1:]  # header


def flight_of(path):
    """``../data/Neophytes/2024/Aarau_1_1/train/images/x.tif`` -> (``Aarau_1_1``, ``2024``)."""
    parts = os.path.normpath(path).split(os.sep)
    return parts[-4], parts[-5]


def site(flight):
    return re.sub(r'_\d+$', '', flight)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()
    def write(path, text):
        # # only when the content changes: a second queue session (other GPU) may be reading it
        if args.dry_run or (os.path.exists(path) and open(path).read() == text):
            return
        open(path, 'w').write(text)
    if not args.dry_run:
        os.makedirs(os.path.join(args.out, 'tiles'), exist_ok=True)
        os.makedirs(os.path.join(args.out, 'excl'), exist_ok=True)

    new, cover, years = defaultdict(list), defaultdict(list), {}
    for d, fl, sp, s, t in read('draws_k10.txt'):
        years[fl] = flight_of(t)[1]
        (new[(sp, fl, int(d))] if s == 'new' else cover[(fl, int(d))]).append(t)
    bg, known = defaultdict(list), defaultdict(list)
    for d, base, t in read('background_tiles.txt'):
        bg[(base, int(d))].append(t)
    for d, base, _, t in read('known_species_tiles.txt'):
        known[(base, int(d))].append(t)

    # # fold holding each flight's site out (test folders of configs/data/split_cv<n>.yaml)
    fold_of = {}
    for n in range(1, 6):
        test = yaml.safe_load(open(f'configs/data/split_cv{n}.yaml'))['image_dir']['test']
        for p in test:
            fold_of.setdefault(site(os.path.normpath(p).split(os.sep)[-2]), f'cv{n}')
    cv3_train = [os.path.normpath(p) for p in yaml.safe_load(open('configs/data/split_cv3.yaml'))['image_dir']['train']]

    jobs = []
    flights = sorted({fl for _, fl, _ in new}, key=lambda f: (fold_of[site(f)] != 'cv3', f))
    for d in (1, 2, 3):
        for fl in flights:
            excl = os.path.join(args.out, 'excl', f'{fl}_d{d}.txt')
            write(excl, '\n'.join(cover[(fl, d)]) + '\n')
            jobs.append(dict(kind='received', job=f'received_{fl}_d{d}', species='-', flight=fl, year=years[fl],
                             draw=d, variant='-', tiles='-', excl=excl, steps=0,
                             received=RECEIVED[fold_of[site(fl)]], train_dirs='-'))
        for (sp, fl, dd), tiles in sorted(new.items(), key=lambda x: (x[0][1], x[0][0])):
            if dd != d:
                continue
            assert len(tiles) == 10, (sp, fl, d)
            sets = {'k10': tiles, 'bg': tiles + bg[(sp, d)], 'bgknown': tiles + bg[(sp, d)] + known[(sp, d)]}
            sets['frz'] = sets['bgknown']
            for v, ts in sets.items():
                assert len(set(ts)) == len(ts), (sp, fl, d, v)
            steps = 30 * math.ceil(len(sets['bgknown']) / 8)
            head = os.path.join(LILLY, f'{sp}_{fl}_k10_s{d}.json')
            if os.path.exists(head):  # her head of this cell and seed: same set size -> same steps
                assert json.load(open(head))['steps'] == steps, (sp, fl, d, steps)
            fd = [os.path.normpath(f'../data/Neophytes/{years[fl]}/{fl}/{x}') for x in ('train', 'test', 'val')]
            train_dirs = cv3_train + [p for p in fd if p not in cv3_train]
            for v in VARIANTS:
                path = os.path.join(args.out, 'tiles', f'{sp}_{fl}_d{d}_{v}.txt')
                write(path, '\n'.join(sets[v]) + '\n')
                jobs.append(dict(kind='ft', job=f'a1_{sp}_{fl}_d{d}_{v}', species=sp, flight=fl, year=years[fl],
                                 draw=d, variant=v, tiles=path, excl=os.path.join(args.out, 'excl', f'{fl}_d{d}.txt'),
                                 steps=steps, received='-',
                                 train_dirs='[' + ','.join(f"'{p}'" for p in train_dirs) + ']'))
    cols = list(jobs[0])
    write(os.path.join(args.out, 'jobs.tsv'), '\t'.join(cols) + '\n' + ''.join(
        '\t'.join(str(j[c]) for c in cols) + '\n' for j in jobs))
    n_ft = sum(j['kind'] == 'ft' for j in jobs)
    print(f'{len(jobs) - n_ft} received passes, {n_ft} fine-tuning runs -> {args.out}/jobs.tsv')
    for j in jobs:
        if j['kind'] == 'ft' and j['variant'] == 'bgknown':
            print(f"  d{j['draw']} {j['species']:14s} @ {j['flight']:17s} {j['steps']} steps")
    for fl in flights:
        print(f'  {fl}: received {fold_of[site(fl)]} ({RECEIVED[fold_of[site(fl)]]})')


if __name__ == '__main__':
    main()
