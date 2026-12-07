"""Jobs of the task 1 tables (site adaption) from the tile lists in splits/task1/.

Reads draws_k10.txt, background_tiles.txt and known_species_tiles.txt (written by
splits/task1/make_tile_lists.py, see splits/task1/README.md) and writes, into OUT:
  tiles/<flight>_d<d>_<variant>.txt   the exact training tiles of one run
  excl/<flight>_d<d>.txt               cover tiles + the 10 local background tiles (left out of scoring)
  jobs.tsv                             received scoring, then fine-tunes, then PlantCLEF heads

Variants: k10 (10 tiles of the flight), bg (+ 10 local background tiles), bgknown (+ 200 background
and up to 50 per species from the fold's training sites), frz (bgknown, encoder frozen;
fine-tuning only). Steps of a cell and draw, for every variant: 30 x ceil(n / 8) with
n = the bgknown set. Received: the received model of the flight's course fold.

    python scripts/task1_jobs.py --out lightning_logs/queue_2026-12-06_task1
    python scripts/task1_jobs.py --out x --dry_run      # checks and counts only, writes nothing
"""
import argparse
import math
import os
import re
from collections import defaultdict

import yaml

SPLITS = 'splits/task1'
FT_VARIANTS = ['k10', 'bg', 'bgknown', 'frz']
PC_VARIANTS = ['k10', 'bg', 'bgknown']
RECEIVED = {'cv1': '20261013_180723.671148_np_cv1_Unet_mit_b2_512_s42',
            'cv2': '20261125_184139.184541_np_cv2_Unet_mit_b2_512_s42',
            'cv3': '20261013_002801.261406_np_cv3_Unet_mit_b2_512_s42',
            'cv4': '20261126_035444.196176_np_cv4_Unet_mit_b2_512_s42',
            'cv5': '20261126_125625.295202_np_cv5_Unet_mit_b2_512_s42'}


def read(name):
    with open(os.path.join(SPLITS, name)) as f:
        lines = [l.rstrip('\n').split('\t') for l in f if not l.startswith('#') and l.strip()]
    return lines[1:]


def flight_of(path):
    """``../data/Neophytes/2024/Aarau_1_1/train/images/x.tif`` -> (``Aarau_1_1``, ``2024``)."""
    parts = os.path.normpath(path).split(os.sep)
    return parts[-4], parts[-5]


def site(flight):
    return re.sub(r'_\d+$', '', flight)


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--dry_run', action='store_true')
    args = ap.parse_args()

    def write(path, text):
        # # only when the content changes: a second queue session may be reading the file
        if args.dry_run or (os.path.exists(path) and open(path).read() == text):
            return
        open(path, 'w').write(text)

    if not args.dry_run:
        os.makedirs(os.path.join(args.out, 'tiles'), exist_ok=True)
        os.makedirs(os.path.join(args.out, 'excl'), exist_ok=True)

    cover, local, order, folds, years = defaultdict(list), defaultdict(list), [], {}, {}
    for d, fold, fl, s, t in read('draws_k10.txt'):
        key = (fl, int(d))
        if key not in folds:
            order.append(key)
            folds[key] = fold
            years[fl] = flight_of(t)[1]
        (cover if s == 'cover' else local)[key].append(t)
        if years[fl] != flight_of(t)[1]:
            raise RuntimeError(f'{fl} spans two years')

    bg, known = defaultdict(list), defaultdict(list)
    for d, fold, t in read('background_tiles.txt'):
        bg[(fold, int(d))].append(t)
    for d, fold, _, t in read('known_species_tiles.txt'):
        known[(fold, int(d))].append(t)

    fold_of = {}
    train_of = {}
    for n in range(1, 6):
        split = yaml.safe_load(open(f'configs/data/split_cv{n}.yaml'))['image_dir']
        train_of[f'cv{n}'] = [os.path.normpath(p) for p in split['train']]
        for p in split['test']:
            fold_of.setdefault(site(os.path.normpath(p).split(os.sep)[-2]), f'cv{n}')

    jobs = []
    for fl, d in order:
        fold = folds[(fl, d)]
        if fold_of[site(fl)] != fold:
            raise RuntimeError(f'{fl} is in {fold} in the tile list but {fold_of[site(fl)]} holds the site out')
        if len(cover[(fl, d)]) != 10:
            raise RuntimeError(f'{fl} draw {d}: {len(cover[(fl, d)])} cover tiles, need 10')
        if len(local[(fl, d)]) != 10:
            raise RuntimeError(f'{fl} draw {d}: {len(local[(fl, d)])} local background tiles')
        excl_tiles = cover[(fl, d)] + local[(fl, d)]
        if len(set(excl_tiles)) != len(excl_tiles):
            raise RuntimeError(f'{fl} draw {d}: cover and local background overlap')
        excl = os.path.join(args.out, 'excl', f'{fl}_d{d}.txt')
        write(excl, '\n'.join(excl_tiles) + '\n')
        src = bg[(fold, d)] + known[(fold, d)]
        sets = {'k10': cover[(fl, d)],
                'bg': cover[(fl, d)] + local[(fl, d)],
                'bgknown': cover[(fl, d)] + src}
        sets['frz'] = sets['bgknown']
        for v, ts in sets.items():
            if len(set(ts)) != len(ts):
                raise RuntimeError(f'{fl} draw {d} {v}: duplicate tiles')
        if set(local[(fl, d)]) & set(src):
            raise RuntimeError(f'{fl} draw {d}: a local background tile is also a source tile')
        steps = 30 * math.ceil(len(sets['bgknown']) / 8)
        fd = [os.path.normpath(f'../data/Neophytes/{years[fl]}/{fl}/{x}') for x in ('train', 'test', 'val')]
        train_dirs = train_of[fold] + [p for p in fd if p not in train_of[fold]]
        dirs = '[' + ','.join(f"'{p}'" for p in train_dirs) + ']'
        jobs.append(dict(kind='received', job=f'received_{fl}_d{d}', fold=fold, flight=fl, year=years[fl],
                         draw=d, variant='-', tiles='-', excl=excl, steps=0,
                         received=RECEIVED[fold], train_dirs='-'))
        for v in FT_VARIANTS:
            path = os.path.join(args.out, 'tiles', f'{fl}_d{d}_{v}.txt')
            write(path, '\n'.join(sets[v]) + '\n')
            jobs.append(dict(kind='ft', job=f'a1_{fl}_d{d}_{v}', fold=fold, flight=fl, year=years[fl],
                             draw=d, variant=v, tiles=path, excl=excl, steps=steps, received=RECEIVED[fold],
                             train_dirs=dirs))
        for v in PC_VARIANTS:
            jobs.append(dict(kind='pc', job=f'pc_{fl}_d{d}_{v}', fold=fold, flight=fl, year=years[fl],
                             draw=d, variant=v, tiles=os.path.join(args.out, 'tiles', f'{fl}_d{d}_{v}.txt'),
                             excl=excl, steps=steps, received='-', train_dirs='-'))

    # # one block per draw, and within it received, then fine-tunes, then PlantCLEF,
    # # so a stopped queue leaves finished draws complete
    jobs.sort(key=lambda j: (j['draw'], {'received': 0, 'ft': 1, 'pc': 2}[j['kind']],
                             order.index((j['flight'], j['draw'])),
                             ['-', 'k10', 'bg', 'bgknown', 'frz'].index(j['variant'])))
    cols = ['kind', 'job', 'fold', 'flight', 'year', 'draw', 'variant', 'tiles', 'excl', 'steps',
            'received', 'train_dirs']
    write(os.path.join(args.out, 'jobs.tsv'), '\t'.join(cols) + '\n' + ''.join(
        '\t'.join(str(j[c]) for c in cols) + '\n' for j in jobs))
    n = {k: sum(j['kind'] == k for j in jobs) for k in ('received', 'ft', 'pc')}
    print(f"{n['received']} received passes, {n['ft']} fine-tunes, {n['pc']} PlantCLEF heads "
          f"-> {args.out}/jobs.tsv")
    for j in jobs:
        if j['kind'] == 'ft' and j['variant'] == 'bgknown' and j['draw'] == 1:
            print(f"  {j['fold']} {j['flight']:18s} draw 1: {j['steps']} steps, received {j['received']}")


if __name__ == '__main__':
    main()
