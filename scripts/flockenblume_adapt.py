"""Flockenblume (Centaurea stoebe) at Volketswil: task 2 on a species no model has seen.

The six species of task 2 were held out artificially: the received model knows all of them.
Centaurea stoebe is in no training set and grows at one site only (../data/NeophytesVolketswil),
so this is the case the task was defined for. Same protocol as the final tables
(splits/task2/README.md): the species is labelled on k = 10 tiles of the flight, both
architectures learn it from the same tiles, the score is its F1 on the rest of the flight.

    PlantCLEF head   frozen PlantCLEF ViT + linear head with 8 classes (background, the six
                     species, C. stoebe), trained from scratch; the code of table A2
                     (scripts/task2_a2_plantclef.py, fewshot_probe.fit_head)
    Fine-tuning      the cv3 received model (MiT-b2 U-Net, 7 classes) with an 8th output row
                     (= mean of the six species rows), fine-tuned with the recipe of table A1
                     (configs/experiment/adapt_novel_a1.yaml on main: AdamW, encoder 5e-5,
                     decoder + head 5e-4, cosine to 1e-6, focal loss, bf16, final weights).
                     Max's code is on main; this is a re-implementation of his recipe.
    Received (k = 0) the cv3 received model as it is. It has no output for the species, so
                     its F1 is 0; scored to see what it predicts on C. stoebe pixels.

Training sets (variants), as in A1 / A2:
    tiles     the k tiles of the new species
    bg        + 200 background-only tiles of the cv3 training sites
    bgknown   + up to 50 tiles per known species of the cv3 training sites
    frz       bgknown with a frozen encoder (fine-tuning only)
    full      reference: every tile of the flight's train folder + the bgknown extras; read
              its score on the test and val folders only
Same in every variant: all labels kept, batch 8, 512 crops, the inverse_image sampler
(lift 0.15, background-only tiles 10 % of the draws), steps = 30 x ceil(n / 8) with n = the
bgknown set (full: its own set), training seed = draw.

    python scripts/flockenblume_adapt.py prepare           # CPU: mask values, stats, tile lists
    python scripts/flockenblume_adapt.py run --dry_run     # CPU: the lists against the folders
    python scripts/flockenblume_adapt.py run               # GPU: train + score, then the table
    python scripts/flockenblume_adapt.py table             # CPU: table.md + cells.csv

`prepare` reads every mask of the site once. It finds the pixel value of the new species
(the one value that is not 0-6, 254 or 255; otherwise pass --new_value), writes the tile
statistics the datasets need (results/flockenblume/stats_pool.csv: the rows of the cv3
training folders from stats_imagewise.csv + one row per Volketswil tile) and the tile lists
(splits/flockenblume/, the format of splits/task2/). Existing lists are never overwritten
with different tiles (--force does).
`run` resumes: a scored model is skipped, a saved head or U-Net is not trained again.
Queue: scripts/queues/queue_2026-12-10_flockenblume.sh. Run from the repo root.
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

G = '/zfs/ai4good/groups/neophytes'
DATA_ROOT = '../data/NeophytesVolketswil'
TRAIN_DATA = 'neophytes_split_cv3_train_512'   # source of the extra tiles = the sites of the base
TEST_DATA = 'neophytes_split_cv3_test'         # whole tiles, normalisation only
BASE_RUN = '20261013_002801.261406_np_cv3_Unet_mit_b2_512_s42'  # the cv3 received model (seed 42)
NEW = dict(name='C. stoebe', color='#8e44ad', stats_name='C_stoebe')
IGNORE_VALUES = (254, 255)                     # unlabelled / uncertain, as in configs/data/data.yaml
FOLDERS = ('train', 'test', 'val')             # folder order of the flight, as in A1 / A2
HEAD_VARIANTS = ['tiles', 'bg', 'bgknown']
FT_VARIANTS = ['tiles', 'bg', 'bgknown', 'frz']
HEADER = {'tiles': '{k} tiles', 'bg': '+ Background', 'bgknown': '+ Bg & known',
          'frz': 'Frozen encoder (+ Bg & known)', 'full': 'All labelled tiles (train folder)'}
MIN_REST = 5                                   # scored tiles with the species a cell needs (task 2)
DEVICE = 'cuda'


# =============================================================================
# the site: files, mask values, statistics
# =============================================================================

def norm(path):
    return os.path.normpath(str(path))


def list_files(folder, sub, extensions):
    """Sorted files below <folder>/<sub>, in the order NeophyteDataset collects them."""
    out = []
    for root, _, files in sorted(os.walk(os.path.join(folder, sub))):
        out.extend(sorted(os.path.join(root, f) for f in files if f.lower().endswith(extensions)))
    return out


def site_folders(data_root):
    """The split folders of the site, each readable (os.walk hides a folder it may not list)."""
    folders = [os.path.join(data_root, s) for s in FOLDERS if os.path.isdir(os.path.join(data_root, s))]
    if not folders:
        raise SystemExit(f'no train / test / val folder under {data_root}')
    locked = [os.path.join(f, sub) for f in folders for sub in ('images', 'masks_prep')
              if not os.access(os.path.join(f, sub), os.R_OK | os.X_OK)]
    if locked:
        raise SystemExit('NOT READABLE for this user:\n  ' + '\n  '.join(locked) + '\n'
                         'The owner of the dataset has to open them for the group, e.g.\n'
                         f'  chgrp -R ai4good {os.path.realpath(data_root)} && '
                         f'chmod -R g+rX {os.path.realpath(data_root)}')
    return folders


def tile_flight(path, fallback):
    """Flight of a tile from its file name ``YYYY_MM_DD_<Site>_<a>_<b>_...``, else fallback."""
    m = re.match(r'\d{4}_\d{2}_\d{2}_(.+?_\d+_\d+)_', os.path.basename(path))
    return m.group(1) if m else fallback


def read_mask_values(path):
    """({value: pixels} of band 1, (height, width), gsd in mm or None) of a mask tile."""
    import rasterio
    with rasterio.open(path) as src:
        band = src.read(1)
        gsd = abs(src.transform.a) * 1000.0
    values, counts = np.unique(band, return_counts=True)
    return {int(v): int(c) for v, c in zip(values, counts)}, band.shape, gsd if 0 < gsd < 1000 else None


def read_image_header(path):
    """(bands, dtype, (height, width)) of an image tile, from its header only."""
    import rasterio
    with rasterio.open(path) as src:
        return src.count, src.dtypes[0], (src.height, src.width)


def scan_site(data_root, workers):
    """One dict per tile of the site: folder, paths, flight, shape, gsd and its mask values."""
    tiles = []
    for folder in site_folders(data_root):
        images = list_files(folder, 'images', ('.tif', '.png', '.jpg'))
        masks = list_files(folder, 'masks_prep', ('.tif', '.png'))
        if len(images) != len(masks) or not images:
            raise SystemExit(f'{folder}: {len(images)} images, {len(masks)} masks')
        stem = lambda p: os.path.splitext(os.path.basename(p))[0].replace('_mask', '')
        other_name = sum(stem(a) != stem(b) for a, b in zip(images, masks))
        if other_name:
            print(f'NOTE {folder}: {other_name} image / mask pairs have different file names '
                  '(the dataset pairs them by sorted position)', flush=True)
        tiles += [dict(folder=os.path.basename(folder), img_path=norm(i), mask_path=norm(m)) for i, m in zip(images, masks)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for t, (values, shape, gsd) in zip(tiles, pool.map(read_mask_values, [t['mask_path'] for t in tiles])):
            t.update(values=values, shape=shape, gsd=gsd)
        for t, (bands, dtype, shape) in zip(tiles, pool.map(read_image_header, [t['img_path'] for t in tiles])):
            t.update(img_bands=bands, img_dtype=dtype, img_shape=shape)
    site = os.path.basename(norm(data_root)).replace('Neophytes', '') or 'site'
    for t in tiles:
        t['flight'] = tile_flight(t['img_path'], site)
    return tiles


def value_table(tiles):
    """{mask value: (tiles with it, pixels)} over the site."""
    out = defaultdict(lambda: [0, 0])
    for t in tiles:
        for v, n in t['values'].items():
            out[v][0] += 1
            out[v][1] += n
    return {v: tuple(out[v]) for v in sorted(out)}


def resolve_values(table, species, new_value, ignore_values):
    """(pixel value of the new species, {mask value: class index or None for ignored}).

    Class indices 1-6 keep their meaning; the new species becomes class len(species) + 1."""
    known = set(range(len(species) + 1))
    ignored = set(IGNORE_VALUES) | set(ignore_values)
    lines = '\n'.join(f'  value {v:>3}: {n:>6} tiles, {px:>13,} px' for v, (n, px) in table.items())
    if new_value is None:
        candidates = [v for v in table if v not in known and v not in ignored]
        if len(candidates) != 1:
            raise SystemExit(
                f'The pixel value of the new species is not obvious. Mask values of the site:\n{lines}\n'
                f'Values 0-{len(species)} are background and the known species, {sorted(ignored)} are ignored; '
                f'{len(candidates)} other values found ({candidates}).\n'
                'Pass --new_value <v> (and --ignore_values for values to leave out of loss and score).')
        new_value = candidates[0]
    if new_value not in table:
        raise SystemExit(f'--new_value {new_value} does not occur in the masks:\n{lines}')
    new_class = len(species) + 1
    if new_value != new_class and new_class in table and new_class not in ignored:
        raise SystemExit(f'value {new_class} occurs next to --new_value {new_value}:\n{lines}')
    to_class = {}
    for v in table:
        if v == new_value:
            to_class[v] = new_class
        elif v in ignored:
            to_class[v] = None
        elif v in known:
            to_class[v] = v
        else:
            raise SystemExit(f'mask value {v} is neither a class nor ignored:\n{lines}\n'
                             'Pass it in --ignore_values to leave it out of loss and score.')
    if new_value in known:
        print(f'WARNING: value {new_value} is class {new_value} in the neophyte masks; in this dataset it '
              f'is read as {NEW["name"]}', flush=True)
    return new_value, to_class


def site_stats(tiles, to_class, stats_names):
    """Rows in the layout of stats_imagewise.csv (dataset_stats.py) for the tiles of the site;
    stats_names in class order, background first, the new species last."""
    import pandas as pd
    rows = []
    for t in tiles:
        px = np.zeros(len(stats_names), dtype=np.int64)
        for v, n in t['values'].items():
            if to_class[v] is not None:
                px[to_class[v]] += n
        present = [s for s, n in zip(stats_names[1:], px[1:]) if n > 0]
        m = re.match(r'(\d{4})_', os.path.basename(t['img_path']))
        row = dict(year=int(m.group(1)) if m else 0, site=t['flight'], split=t['folder'], img_path=t['img_path'],
                   mask_path=t['mask_path'], nodata_px=0, total_px=int(t['shape'][0] * t['shape'][1]))
        row.update({f'{s}_px': int(n) for s, n in zip(stats_names, px)})
        row['only_background'] = int(not present)
        row.update({f'only_{s}': int(present == [s]) for s in stats_names[1:]})
        rows.append(row)
    return pd.DataFrame(rows)


# =============================================================================
# tile lists (the format of splits/task2/)
# =============================================================================

def draw_new_tiles(vol, col, k, seed, min_px):
    """{flight: (the k tiles, tiles with the species)}: k random tiles with the species per
    flight, RandomState(seed) over the flight's tiles in dataset order (train, test, val;
    sorted names). A flight needs k + MIN_REST tiles with the species."""
    out = {}
    for flight in sorted(vol['site'].unique()):
        d = vol[(vol['site'] == flight) & (vol[col] >= min_px)]
        if len(d) < k + MIN_REST:
            continue
        pick = np.sort(np.random.RandomState(seed).choice(len(d), k, replace=False))
        out[flight] = (d['img_path'].iloc[pick].tolist(), len(d))
    return out


def draw_extras(src, species, seed, replay_k=50, bg_k=200):
    """Rows of the source tiles: up to replay_k per known species (class order), then bg_k
    background-only ones, RandomState(seed): the rule of fewshot_probe.adapt_selection and
    of splits/task2/make_tile_lists.py."""
    rng = np.random.RandomState(seed)
    sel = np.zeros(len(src), bool)

    def draw(mask, k):
        idx = np.flatnonzero(mask)
        return idx if len(idx) <= k else np.sort(rng.choice(idx, k, replace=False))
    for s in species:
        sel[draw((src[f'{s}_px'] > 0).to_numpy(), replay_k)] = True
    sel[draw((src['only_background'] == 1).to_numpy(), bg_k)] = True
    return sel


def write_checked(path, text, force):
    """Write text; an existing file with other content is kept unless force."""
    if os.path.exists(path):
        with open(path) as f:
            if f.read() == text:
                return 'unchanged'
        if not force:
            raise SystemExit(f'{path} exists with OTHER content. Models may have been trained on its tiles: '
                             'keep it, or rerun with --force to replace it.')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)
    return 'written'


def prepare(args):
    import pandas as pd
    import fewshot_probe as fp

    cfg = fp.compose_cfg([f'data={TRAIN_DATA}']).data
    species = list(fp.species_classes(cfg.classes))            # the six known species, class order
    stats_names = [cfg.classes[0].stats_name] + species + [NEW['stats_name']]
    new_col = f"{NEW['stats_name']}_px"

    tiles = scan_site(args.data_root, args.num_workers)
    table = value_table(tiles)
    new_value, to_class = resolve_values(table, species, args.new_value, args.ignore_values)
    shapes = sorted({t['shape'] for t in tiles})
    gsd = [t['gsd'] for t in tiles if t['gsd']]
    print(f'{len(tiles)} tiles under {args.data_root}: '
          + ', '.join(f"{f} {sum(t['folder'] == f for t in tiles)}" for f in FOLDERS), flush=True)
    print('mask values (band 1): ' + '; '.join(
        f"{v} -> {'ignored' if to_class[v] is None else stats_names[to_class[v]]} ({n} tiles, {px:,} px)"
        for v, (n, px) in table.items()), flush=True)
    print(f'tile sizes {shapes}; pixel size '
          + (f'{np.median(gsd):.2f} mm (median; {min(gsd):.2f}-{max(gsd):.2f}), the training tiles have ~2.3 mm'
             if gsd else 'unknown (masks not georeferenced)'), flush=True)
    bands, dtypes = sorted({t['img_bands'] for t in tiles}), sorted({t['img_dtype'] for t in tiles})
    other_shape = sum(t['img_shape'] != t['shape'] for t in tiles)
    print(f'images: bands {bands}, dtype {dtypes}; image and mask of the same size: '
          f'{len(tiles) - other_shape} of {len(tiles)} (the training tiles: 8 bit, bands 1-3 = RGB)', flush=True)
    if min(bands) < 3 or dtypes != ['uint8'] or other_shape:
        raise SystemExit('The images do not have the format the models were trained on (see the line above); '
                         'scores on them would not mean anything. Nothing was written.')
    if any(h % 32 or w % 32 for h, w in shapes):
        print('WARNING: tile sizes that are no multiple of 32; the U-Net needs one', flush=True)

    vol = site_stats(tiles, to_class, stats_names)
    for flight in sorted(vol['site'].unique()):
        d = vol[vol['site'] == flight]
        print(f'flight {flight}: {len(d)} tiles; with {NEW["name"]}: {int((d[new_col] > 0).sum())} '
              f'({", ".join(f"{f} {int(((d[new_col] > 0) & (d.split == f)).sum())}" for f in FOLDERS)}), '
              f'{int(d[new_col].sum()):,} px = {100 * d[new_col].sum() / max(d.total_px.sum(), 1):.3f} % of the flight; '
              + 'known species: ' + (', '.join(f'{s} {int((d[f"{s}_px"] > 0).sum())}' for s in species
                                               if (d[f'{s}_px'] > 0).any()) or 'none') + ' (tiles)', flush=True)

    # # source tiles of the extras: the cv3 training folders (config order, sorted names),
    # # without the tiles NeophyteDataset drops (no pixel of any class)
    st = pd.read_csv(cfg.dataset_stats)
    st['img_path'] = st['img_path'].map(norm)
    st['folder'] = st['img_path'].map(lambda p: os.path.dirname(os.path.dirname(p)))
    st['name'] = st['img_path'].map(os.path.basename)
    class_cols = [f'{s}_px' for s in stats_names[:-1]]
    every = pd.concat([st[st['folder'] == norm(f)].sort_values('name') for f in cfg.image_dir.train])
    every = every.drop(columns=['folder', 'name'])
    src = every[every[class_cols].sum(axis=1) > 0]
    if src.empty:
        raise SystemExit(f'no tile of the {TRAIN_DATA} folders in {cfg.dataset_stats}')

    # # the statistics keep every tile of the folders: NeophyteDataset looks each file up
    pool = pd.concat([every, vol], ignore_index=True)
    num = pool.select_dtypes('number').columns
    pool[num] = pool[num].fillna(0)                 # new-species columns of the source, phenology of the site
    if pool['img_path'].duplicated().any():
        raise SystemExit('a tile is listed twice in the pooled statistics')
    os.makedirs(os.path.dirname(args.stats), exist_ok=True)
    pool.to_csv(args.stats, index=False)
    print(f'{args.stats}: {len(src)} source tiles ({TRAIN_DATA}) + {len(vol)} tiles of the site', flush=True)

    head = (f'# Flockenblume ({NEW["name"]}) at Volketswil, written by scripts/flockenblume_adapt.py prepare '
            '(splits/flockenblume/README.md).\n# Tile paths relative to the repo root.\n')
    known_rows, bg_rows, log = [], [], []
    for d in args.draws:
        sel = draw_extras(src, species, d)
        ex = src[sel]
        is_bg = (ex['only_background'] == 1).to_numpy()
        in_tile = lambda r: ','.join(s for s in species if r[f'{s}_px'] > 0)
        bg_rows += [(d, NEW['stats_name'], p) for p in ex['img_path'][is_bg]]
        known_rows += [(d, NEW['stats_name'], in_tile(r), r['img_path']) for _, r in ex[~is_bg].iterrows()]
        log.append(f'# extras draw {d}: {int(is_bg.sum())} background-only, {int((~is_bg).sum())} known-species tiles '
                   + str({s: int((ex[f"{s}_px"] > 0).sum()) for s in species}))
    status = {}
    status['background_tiles.txt'] = write_checked(
        os.path.join(args.splits, 'background_tiles.txt'),
        head + '# 200 background-only tiles of the cv3 training sites. base = the new species.\n'
        'draw\tbase\ttile\n' + ''.join('\t'.join(map(str, r)) + '\n' for r in bg_rows), args.force)
    status['known_species_tiles.txt'] = write_checked(
        os.path.join(args.splits, 'known_species_tiles.txt'),
        head + '# Up to 50 tiles per known species of the cv3 training sites.\n' + '\n'.join(log)
        + '\ndraw\tbase\tspecies_in_tile\ttile\n' + ''.join('\t'.join(map(str, r)) + '\n' for r in known_rows),
        args.force)
    for k in args.k:
        rows, klog = [], []
        for d in args.draws:
            cells = draw_new_tiles(vol, new_col, k, d, args.min_px)
            if not cells:
                raise SystemExit(f'no flight with {k} + {MIN_REST} tiles of {NEW["name"]} (>= {args.min_px} px)')
            for flight, (new, n_with) in cells.items():
                rows += [(d, flight, NEW['stats_name'], 'new', p) for p in new]
                rows += [(d, flight, '-', 'cover', p) for p in new]
                klog.append(f'# draw {d} @ {flight}: {k} of {n_with} tiles with the species; '
                            f'{n_with - k} left in the rest of the flight')
        status[f'draws_k{k}.txt'] = write_checked(
            os.path.join(args.splits, f'draws_k{k}.txt'),
            head + f'# set=new: the {k} training tiles of the species (RandomState(draw) over the tiles of the flight\n'
            f'#   with >= {args.min_px} px of it). set=cover: the tiles left out of scoring (here the same tiles).\n'
            + '\n'.join(klog) + '\ndraw\tflight\tspecies\tset\ttile\n'
            + ''.join('\t'.join(map(str, r)) + '\n' for r in rows), args.force)
        print('\n'.join(klog), flush=True)
    print('\n'.join(log), flush=True)
    meta = dict(data_root=args.data_root, dataset=os.path.basename(norm(args.data_root)), new_species=NEW['stats_name'],
                new_value=new_value, new_class=len(species) + 1,
                value_mapping={str(v): ('ignore' if c is None else c) for v, c in to_class.items()},
                min_px=args.min_px, source=TRAIN_DATA, mask_values={str(v): list(x) for v, x in table.items()},
                flights=sorted(vol['site'].unique()))
    status['dataset.json'] = write_checked(os.path.join(args.splits, 'dataset.json'),
                                           json.dumps(meta, indent=1) + '\n', args.force)
    print(f'{args.splits}: ' + ', '.join(f'{n} {s}' for n, s in status.items()), flush=True)


def load_lists(splits, k):
    """({(flight, draw): {variant: [tile paths]}}, {(flight, draw): set of cover tiles})."""
    from scripts.task2_a2_plantclef import read_rows

    new, cover, bg, known = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for d, fl, sp, s, t in read_rows(os.path.join(splits, f'draws_k{k}.txt')):
        (new[(fl, int(d))] if s == 'new' else cover[(fl, int(d))]).append(norm(t))
    for d, _, t in read_rows(os.path.join(splits, 'background_tiles.txt')):
        bg[int(d)].append(norm(t))
    for d, _, _, t in read_rows(os.path.join(splits, 'known_species_tiles.txt')):
        known[int(d)].append(norm(t))
    sets = {}
    for (fl, d), tiles in new.items():
        s = {'tiles': tiles, 'bg': tiles + bg[d], 'bgknown': tiles + bg[d] + known[d]}
        assert len(tiles) == k and bg[d] and known[d], (fl, d)
        assert all(len(set(ts)) == len(ts) for ts in s.values()), (fl, d)
        assert set(tiles) <= set(cover[(fl, d)]), (fl, d)   # the k tiles are never scored
        sets[(fl, d)] = s
    return sets, {key: set(v) for key, v in cover.items()}


# =============================================================================
# models
# =============================================================================

def site_cfg(data, meta, stats):
    """A data config with the new species as the last class and the masks of the site mapped
    onto the class scheme."""
    from omegaconf import open_dict
    import fewshot_probe as fp

    cfg = fp.compose_cfg([f'data={data}']).data
    ignore = int(cfg.ignore_index)
    mapping = {int(v): (ignore if c == 'ignore' else int(c)) for v, c in meta['value_mapping'].items()}
    mapping.update({v: ignore for v in IGNORE_VALUES})
    # # NeophyteDataset replaces the values one after the other: the ignored ones first, so
    # # that a value turned into a class is never replaced a second time
    mapping = dict(sorted(mapping.items(), key=lambda vc: vc[1] != ignore))
    with open_dict(cfg):
        cfg.classes[int(meta['new_class'])] = dict(NEW)
        cfg.value_mapping[meta['dataset']] = {v: c for v, c in mapping.items() if v != c}
        cfg.dataset_stats = stats
    assert sorted(int(i) for i in cfg.classes.keys()) == list(range(int(meta['new_class']) + 1))
    return cfg


def make_dataset(dirs, cfg, transforms):
    from datasets.neophyte_dataset import NeophyteDataset
    from utils.transform_utils import get_transforms

    return NeophyteDataset(list(dirs), cfg.classes,
                           transform=get_transforms(transforms, cfg.transforms_additional_targets),
                           dataset_stats=cfg.dataset_stats, value_mapping=cfg.value_mapping,
                           ignore_index=cfg.ignore_index, max_nodata_frac=None)


def train_loader(pool, sel, cfg, seed, num_workers):
    """The loader of the A1 / A2 runs on the listed tiles: the inverse_image sampler over the
    set, len(set) draws per pass, batch 8 (scripts/task2_a2_plantclef.train_head)."""
    from pytorch_lightning import seed_everything
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from fewshot_probe import subset_dataset

    seed_everything(seed, workers=True)
    train = subset_dataset(pool, sel)
    train.sample_weights = train.calculate_sample_weights(
        weighted_sampling=cfg.weighted_sampling, cap_quantile=None, lift_quantile=cfg.lift_quantile,
        bg_fraction=cfg.bg_fraction, min_strat_images=cfg.min_strat_images)
    sampler = WeightedRandomSampler(train.sample_weights, len(train), replacement=True)
    return DataLoader(train, batch_size=cfg.batch_size_train, num_workers=num_workers, drop_last=False,
                      persistent_workers=num_workers > 0, sampler=sampler)


def load_base(ckpt, num_classes):
    """The received U-Net with output rows for num_classes classes: its own rows, then new
    rows that start as the mean of its species rows (background, row 0, left out)."""
    import torch
    import torch.nn as nn
    from models.semseg_plm import SegmentationModel

    model = SegmentationModel.load_from_checkpoint(ckpt, weights_only=False, map_location='cpu')
    if model.elevation_fusion is not None or set(model.in_channels or {'image': 3}) != {'image'}:
        raise ValueError(f'{ckpt} is not an RGB-only model')
    model.set_patch_2_img_size(False)  # whole tiles, as test.py
    conv = model.model.segmentation_head[0]
    k = conv.out_channels
    if num_classes > k:
        new = nn.Conv2d(conv.in_channels, num_classes, conv.kernel_size, conv.stride, conv.padding,
                        bias=conv.bias is not None)
        with torch.no_grad():
            new.weight[:k] = conv.weight
            new.weight[k:] = conv.weight[1:].mean(0, keepdim=True)
            if conv.bias is not None:
                new.bias[:k] = conv.bias
                new.bias[k:] = conv.bias[1:].mean()
        model.model.segmentation_head[0] = new
        model.num_classes = num_classes
    return model, k


def finetune(ckpt, loader, num_classes, steps, args, name, freeze):
    """The A1 recipe on a manual loop: AdamW with the encoder at ft_lr and decoder + head at
    ft_head_lr, cosine over the steps to 1e-6, the model's focal loss, bf16, final weights."""
    import torch

    model, _ = load_base(ckpt, num_classes)
    model = model.cuda().train()
    net = model.model
    if freeze:
        net.encoder.requires_grad_(False)
        net.encoder.eval()               # no drop-path in a frozen encoder
    groups = [dict(params=[p for p in net.encoder.parameters() if p.requires_grad], lr=args.ft_lr),
              dict(params=list(net.decoder.parameters()), lr=args.ft_head_lr),
              dict(params=list(net.segmentation_head.parameters()), lr=args.ft_head_lr)]
    optimizer = torch.optim.AdamW([g for g in groups if g['params']], lr=args.ft_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-6)
    step = 0
    for epoch in range(math.ceil(steps / len(loader))):
        for batch in loader:
            if step >= steps:
                break
            x, y = batch['image'].cuda(non_blocking=True), batch['mask'].cuda(non_blocking=True).long()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = model.criterion(model._forward(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
        if epoch % 10 == 9 or step >= steps:
            print(f'{name} epoch {epoch}: step {step}/{steps}, loss {loss.item():.4f}', flush=True)
    return model.eval()


def unet_predictor(model, num_classes):
    """Probabilities (B, num_classes, H, W) of a U-Net on whole tiles; a model with fewer
    outputs (the received one) never predicts the classes it lacks."""
    import torch
    import torch.nn.functional as F

    def predict(batch):
        inputs, _ = model.prepare_inputs(batch)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            probs = model(inputs.cuda(non_blocking=True))
        return F.pad(probs, (0, 0, 0, 0, 0, num_classes - probs.shape[1]))
    return predict


def score_pass(predictors, cover, loader, group_of, num_classes, ignore_index, max_batches=None):
    """One pass over the tiles of the site, the cover tiles left out. Returns
    ({name: {group: confusion matrix}}, {group: scored tiles})."""
    import torch
    from tqdm import tqdm
    from fewshot_probe import Scorer

    scorers = {name: Scorer(num_classes, ignore_index, DEVICE, ap_classes=[]) for name in predictors}
    n_scored = defaultdict(int)
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc='Scoring', mininterval=60)):
            if max_batches is not None and i >= max_batches:
                break
            paths = [norm(p) for p in batch['name']]
            idx = [j for j, p in enumerate(paths) if p not in cover]
            if not idx:
                continue
            target = batch['mask'].to(DEVICE).long()[idx]
            groups = [group_of[paths[j]] for j in idx]
            for g in groups:
                n_scored[g] += 1
            for name, predict in predictors.items():
                scorers[name].update(predict(batch)[idx], target, groups)
    k = num_classes
    return ({name: {g: c.view(k, k).cpu().numpy() for g, c in s.site_conf.items()} for name, s in scorers.items()},
            dict(n_scored))


def group_sum(confs, flight, folders=FOLDERS, other=False):
    """Confusion matrix over the groups '<flight>/<folder>' of the flight (other: of the
    other flights of the site), or None."""
    picked = [np.asarray(c) for g, c in confs.items()
              if (g.split('/')[0] != flight if other else g.split('/')[0] == flight and g.split('/')[1] in folders)]
    return sum(picked) if picked else None


def run(args):
    import torch
    from torch.utils.data import DataLoader
    import fewshot_probe as fp
    from scripts.task2_a2_plantclef import rows_of

    with open(os.path.join(args.splits, 'dataset.json')) as f:
        meta = json.load(f)
    c_new, sp_new = int(meta['new_class']), meta['new_species']
    cfg, td = site_cfg(TRAIN_DATA, meta, args.stats), site_cfg(TEST_DATA, meta, args.stats)
    num_classes = len(cfg.classes)
    class_names = [cfg.classes[i].name for i in range(num_classes)]
    sets, cover = load_lists(args.splits, args.k)
    cells = sorted((fl, d) for fl, d in sets if d in args.draws and (not args.flights or fl in args.flights))
    if not cells:
        raise SystemExit(f'no cell in {args.splits}/draws_k{args.k}.txt with these --flights / --draws')
    smoke = bool(args.max_steps or args.max_test_batches)
    site_dirs = [norm(f) for f in site_folders(meta['data_root'])]
    source_dirs = [norm(p) for p in cfg.image_dir.train]
    ckpts = sorted(glob.glob(os.path.join(args.base_logs, args.base_run, 'checkpoints', 'best_epoch=*.ckpt')))
    use_base = bool(args.ft_variants) or not args.no_received
    if use_base and len(ckpts) != 1:
        raise SystemExit(f'{len(ckpts)} best checkpoints of {args.base_run} under {args.base_logs}')
    print(f'{len(cells)} cells (flight x draw) x heads {args.head_variants} ({args.backbone}) + fine-tuning '
          f'{args.ft_variants}' + ('' if args.no_received else ' + the received model') + f'; k = {args.k}; '
          f'classes {class_names}; value mapping of {meta["dataset"]}: {dict(cfg.value_mapping[meta["dataset"]])}',
          flush=True)

    # # training pool: the cv3 training folders + the site; the lists pick the tiles
    pool = make_dataset(source_dirs + site_dirs, cfg, cfg.train_transforms)
    p_paths = np.array([norm(p) for p in pool.stats_df.index])
    p_site = np.isin([os.path.dirname(os.path.dirname(p)) for p in p_paths], site_dirs)
    test = make_dataset(site_dirs, td, td.test_transforms)
    tdf = test.stats_df
    t_paths = np.array([norm(p) for p in tdf.index])
    t_folder = np.array([p.split(os.sep)[-3] for p in t_paths])
    group_of = {p: f'{fl}/{fo}' for p, fl, fo in zip(t_paths, tdf['site'], t_folder)}
    t_new = (tdf[f'{sp_new}_px'] > 0).to_numpy()
    print(f'pool: {len(p_paths)} tiles ({int(p_site.sum())} of the site); scored set: {len(t_paths)} tiles of the '
          f'site, {int(t_new.sum())} with {NEW["name"]}', flush=True)

    backbone = probe = None
    if args.head_variants and args.backbone in fp.VIT_MODEL_CFG:
        weights = fp.compose_cfg([f'model={fp.VIT_MODEL_CFG[args.backbone]}']).model.encoder_weights_path
        if weights and not os.path.isfile(weights):
            raise SystemExit(f'backbone weights of {args.backbone} not found: {weights}')
    if not args.dry_run:
        os.makedirs(args.out, exist_ok=True)
        if args.head_variants:
            backbone = fp.build_backbone(args.backbone).cuda().eval().requires_grad_(False)
            probe = fp.ProbePredictor(backbone, args.window)

    for fl, d in cells:
        s = dict(sets[(fl, d)])
        in_flight = (tdf['site'] == fl).to_numpy()
        in_cover = rows_of(t_paths, cover[(fl, d)], f'cover tiles of {fl} d{d}')
        n_rest = int((t_new & in_flight & ~in_cover).sum())
        n_holdout = int((t_new & in_flight & ~in_cover & np.isin(t_folder, ['test', 'val'])).sum())
        wanted = set(args.head_variants) | set(args.ft_variants)
        if 'full' in wanted:
            train_folder = [p for p, f, ok in zip(t_paths, t_folder, in_flight) if ok and f == 'train']
            s['full'] = train_folder + [p for p in s['bgknown'] if p not in set(train_folder)]
        sel = {v: rows_of(p_paths, s['bgknown' if v == 'frz' else v], f'{fl} d{d} {v}') for v in sorted(wanted)}
        epoch_steps = lambda v: args.epochs * math.ceil(len(s['full' if v == 'full' else 'bgknown']) / cfg.batch_size_train)
        n_with = int((rows_of(p_paths, s['tiles'], f'{fl} d{d} tiles') & (pool.stats_df[f'{sp_new}_px'] > 0).to_numpy()).sum())
        print(f'{fl} d{d}: tiles found ' + ', '.join(f'{v} {int(m.sum())}' for v, m in sel.items())
              + f'; {n_with} of the {args.k} with the species; {epoch_steps("bgknown")} steps'
              + (f' (full: {epoch_steps("full")})' if 'full' in wanted else '')
              + f'; scored: {int((in_flight & ~in_cover).sum())} tiles of the flight, {n_rest} with the species '
              f'({n_holdout} in the test + val folders)', flush=True)
        if n_with != args.k or n_rest < MIN_REST:
            raise ValueError(f'{fl} d{d}: {n_with} training and {n_rest} scored tiles with the species')
        if args.dry_run:
            continue

        jobs = [('head', v, f'{args.backbone}_{fl}_k{args.k}_d{d}_{v}') for v in args.head_variants]
        jobs += [('ft', v, f'ft_{fl}_k{args.k}_d{d}_{v}') for v in args.ft_variants]
        if not args.no_received:
            jobs.append(('received', None, f'received_{fl}_k{args.k}_d{d}'))
        done = lambda n: os.path.exists(os.path.join(args.out, n + '.json'))
        jobs = [j for j in jobs if smoke or not done(j[2])]
        if not jobs:
            print(f'{fl} d{d}: everything scored, skipped', flush=True)
            continue

        common = dict(new_species=sp_new, new_class=c_new, flight=fl, draw=d, seed=d, k=args.k, n_new_tiles=n_with,
                      rest_tiles_with_species=n_rest, holdout_tiles_with_species=n_holdout,
                      class_names=class_names, splits=args.splits)

        def build(kind, v, name):
            """(model, info) of one job: loaded if it was saved, trained otherwise."""
            if kind == 'received':
                model, _ = load_base(ckpts[0], num_classes=0)
                return model.cuda().eval(), dict(common, arm='received', variant='k0', method='received', ckpt=ckpts[0])
            steps = min(epoch_steps(v), args.max_steps or 10 ** 9)
            info = dict(common, arm=kind, variant=v, steps=steps, epochs=args.epochs,
                        batch_size=int(cfg.batch_size_train), n_train_tiles=int(sel[v].sum()), num_classes=num_classes)
            path = os.path.join(args.out, f'{name}_head.pt' if kind == 'head' else f'{name}_unet.pt')
            if not smoke and os.path.exists(path):
                if kind == 'head':
                    loaded = fp.load_head(path, backbone, args.backbone)
                    if loaded is not None:
                        print(f'{name}: head loaded from {path}', flush=True)
                        return loaded
                else:
                    saved = torch.load(path, map_location='cpu', weights_only=False)
                    model, _ = load_base(ckpts[0], num_classes)
                    model.model.load_state_dict(saved['state_dict'])
                    print(f'{name}: U-Net loaded from {path}', flush=True)
                    return model.cuda().eval(), saved['info']
            start = time.time()
            loader = train_loader(pool, sel[v], cfg, d, args.num_workers)
            if kind == 'head':
                model = fp.fit_head(backbone, loader, num_classes, cfg.ignore_index, steps, args.lr, name)
                info.update(backbone=args.backbone, method=f'head_{args.backbone}', lr=args.lr)
                state = model.state_dict()
            else:
                model = finetune(ckpts[0], loader, num_classes, steps, args, name, freeze=v == 'frz')
                info.update(method='ft_received', base=ckpts[0], lr=args.ft_lr, head_lr=args.ft_head_lr,
                            frozen_encoder=v == 'frz')
                state = model.model.state_dict()
            info.update(train_minutes=round((time.time() - start) / 60, 2),
                        train_tiles=[os.path.basename(p) for p in loader.dataset.image_files])
            if not smoke and not (kind == 'ft' and args.no_save_unet):
                torch.save({'state_dict': state, 'info': info}, path)
            print(f"{name}: {info['n_train_tiles']} tiles, {steps} steps, {info['train_minutes']} min", flush=True)
            return model, info

        predictors, meta_of = {}, {}
        for kind, v, name in jobs:
            model, meta_of[name] = build(kind, v, name)
            predictors[name] = probe(model) if kind == 'head' else unet_predictor(model, num_classes)

        loader = DataLoader(test, batch_size=td.batch_size_test, shuffle=False, num_workers=args.num_workers)
        start = time.time()
        confs, n_scored = score_pass(predictors, cover[(fl, d)], loader, group_of, num_classes, td.ignore_index,
                                     max_batches=args.max_test_batches)
        print(f'{fl} d{d}: {len(predictors)} models scored on {sum(n_scored.values())} tiles in '
              f'{(time.time() - start) / 60:.0f} min', flush=True)
        for name, by_group in confs.items():
            r = dict(meta_of[name], conf_by_group={g: c.tolist() for g, c in by_group.items()}, n_scored_tiles=n_scored)
            for key, conf in (('rest', group_sum(by_group, fl)), ('holdout', group_sum(by_group, fl, ('test', 'val'))),
                              ('other', group_sum(by_group, fl, other=True))):
                if conf is None:
                    continue
                sc = fp.class_scores(conf)
                r.update({f'{key}_f1': sc['F1'][c_new], f'{key}_precision': sc['Precision'][c_new],
                          f'{key}_recall': sc['Recall'][c_new], f'{key}_conf': conf.tolist()})
            key = 'holdout' if r.get('variant') == 'full' else 'rest'
            if f'{key}_f1' in r:
                print(f"{name}: {'test + val folders' if key == 'holdout' else 'rest of flight'} F1 "
                      f"{r[f'{key}_f1']:.3f} (P {r[f'{key}_precision']:.3f}, R {r[f'{key}_recall']:.3f})", flush=True)
            fp.write_json(os.path.join(args.out, f'{name}.json'), r)
        del predictors, model
        torch.cuda.empty_cache()
    if not args.dry_run and not smoke:
        table(args)


# =============================================================================
# table
# =============================================================================

def table(args):
    """table.md and cells.csv in --out."""
    import pandas as pd

    results = []
    for path in sorted(glob.glob(os.path.join(args.out, '*.json'))):
        with open(path) as f:
            r = json.load(f)
        if 'arm' in r and r.get('k') == args.k and 'rest_f1' in r:
            results.append(r)
    if not results:
        raise SystemExit(f'no scored model with k = {args.k} in {args.out}')
    arm_name = {'ft': 'Fine-tuning', 'head': 'PlantCLEF head', 'received': 'Received (k = 0)'}
    rows = [dict(flight=r['flight'], draw=r['draw'], arm=r['arm'], variant=r['variant'],
                 **{f'{key}_{m}': r.get(f'{key}_{long}') for key in ('rest', 'holdout', 'other')
                    for m, long in (('F1', 'f1'), ('P', 'precision'), ('R', 'recall'))},
                 train_tiles=r.get('n_train_tiles'), steps=r.get('steps'), minutes=r.get('train_minutes'))
            for r in results]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, 'cells.csv'), index=False)
    draws = sorted(int(d) for d in df.draw.unique())
    num = lambda v: '–' if v is None or not np.isfinite(v) else f'{v:.3f}'

    def cell(flight, arm, variant, col):
        x = df[(df.flight == flight) & (df.arm == arm) & (df.variant == variant)][col].astype(float).dropna()
        if x.empty:
            return '–'
        std = f'±{x.std(ddof=args.ddof):.3f}' if len(x) > args.ddof else ''
        return f'{x.mean():.3f}{std}' + ('' if len(x) == len(draws) else f' (n={len(x)})')

    names = results[0]['class_names']
    c_new = results[0]['new_class']
    out = [f'# Flockenblume ({NEW["name"]}) at Volketswil: a species no model has seen', '',
           f'The species is labelled on {args.k} tiles of the flight (draws {draws}). Score: F1 of the species '
           'on the rest of the flight (every tile of its train, test and val folders minus the training tiles). '
           f'Cells: mean ± std over the draws (ddof = {args.ddof}). Fine-tuning starts from the cv3 received model '
           'with a new output row; the PlantCLEF head is trained from scratch on a frozen PlantCLEF ViT. '
           'The received model itself has no output for the species: its F1 is 0.', '']
    for flight in sorted(df.flight.unique()):
        n = next(r for r in results if r['flight'] == flight)
        out += [f'## {flight}: rest of the flight', '',
                f"{n['rest_tiles_with_species']} scored tiles with the species (draw {n['draw']}).", '']
        for metric, title in (('F1', 'F1'), ('P', 'Precision'), ('R', 'Recall')):
            out += [f'**{title}**', '', '| Training tiles | Fine-tuning | PlantCLEF head |', '|---|---|---|']
            for v in ['tiles', 'bg', 'bgknown', 'frz']:
                out.append(f'| {HEADER[v].format(k=args.k)} | {cell(flight, "ft", v, f"rest_{metric}")} | '
                           + ('–' if v == 'frz' else cell(flight, 'head', v, f'rest_{metric}')) + ' |')
            out.append('')

        out += ['**Per draw (F1)**', '', '| Model | ' + ' | '.join(f'draw {d}' for d in draws) + ' |',
                '|---|' + '---|' * len(draws)]
        for arm in ('ft', 'head'):
            for v in ['tiles', 'bg', 'bgknown', 'frz']:
                x = df[(df.flight == flight) & (df.arm == arm) & (df.variant == v)].set_index('draw')['rest_F1']
                if len(x):
                    out.append(f'| {arm_name[arm]}, {HEADER[v].format(k=args.k)} | '
                               + ' | '.join(num(x.get(d)) for d in draws) + ' |')
        out.append('')

        # # reference: all labels of the train folder, scored on the test + val folders
        full = df[(df.flight == flight) & (df.variant == 'full')]
        if len(full):
            out += ['**Reference: all labelled tiles of the train folder** (F1 on the test + val folders of the '
                    'flight; the same tiles for both columns)', '',
                    f'| Model | {args.k} tiles, + Bg & known | All tiles of the train folder | Training tiles |',
                    '|---|---|---|---|']
            for arm in ('ft', 'head'):
                for _, r in full[full.arm == arm].iterrows():
                    few = df[(df.flight == flight) & (df.arm == arm) & (df.variant == 'bgknown') & (df.draw == r.draw)]
                    out.append(f"| {arm_name[arm]} (draw {r.draw}) | "
                               f"{num(few['holdout_F1'].iloc[0]) if len(few) else '–'} | {num(r.holdout_F1)} | "
                               f"{int(r.train_tiles)} |")
            out.append('')

        # # what the models predict where the species grows, and their false alarms
        out += ['**Pixels of the species: predicted as** (% of its labelled pixels, summed over the draws)', '',
                '| Model | ' + ' | '.join(names) + ' |', '|---|' + '---|' * len(names)]
        alarms = []
        for arm, v in [('received', 'k0')] + [(a, x) for a in ('ft', 'head') for x in ('tiles', 'bg', 'bgknown', 'frz')]:
            confs = [np.asarray(r['rest_conf']) for r in results
                     if r['flight'] == flight and r['arm'] == arm and r['variant'] == v]
            if not confs:
                continue
            conf = sum(confs)
            label = arm_name[arm] if arm == 'received' else f'{arm_name[arm]}, {HEADER[v].format(k=args.k)}'
            row = conf[c_new] / max(conf[c_new].sum(), 1)
            out.append(f'| {label} | ' + ' | '.join(f'{100 * x:.1f}' for x in row) + ' |')
            known = conf[:, 1:c_new].sum() - np.trace(conf[1:c_new, 1:c_new])
            alarms.append(f'| {label} | {100 * known / max(conf.sum(), 1):.3f} | '
                          f'{100 * (conf[:, c_new].sum() - conf[c_new, c_new]) / max(conf.sum(), 1):.3f} |')
        out += ['', '**False alarms** (% of all scored pixels)', '',
                '| Model | predicted as a known species, wrongly | predicted as the new species, wrongly |',
                '|---|---|---|'] + alarms + ['']
        if df[df.flight == flight]['other_F1'].notna().any():
            out += ['**Other flights of the site** (F1, + Bg & known): fine-tuning '
                    f'{cell(flight, "ft", "bgknown", "other_F1")}, PlantCLEF head '
                    f'{cell(flight, "head", "bgknown", "other_F1")}', '']
    timing = df[df.arm.isin(['ft', 'head']) & (df.variant == 'bgknown')].groupby('arm')[['train_tiles', 'minutes']].mean()
    if len(timing):
        out += ['## Cost (+ Bg & known, mean per run)', '', '| Model | Training tiles | Training time |', '|---|---|---|']
        out += [f'| {arm_name[a]} | {r.train_tiles:.0f} | {r.minutes:.1f} min |' for a, r in timing.iterrows()] + ['']
    text = '\n'.join(out)
    print(text)
    with open(os.path.join(args.out, 'table.md'), 'w') as f:
        f.write(text + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['prepare', 'run', 'table'])
    p.add_argument('--splits', default='splits/flockenblume', help='the tile lists')
    p.add_argument('--stats', default='results/flockenblume/stats_pool.csv',
                   help='tile statistics of the training pool + the site (written by prepare)')
    p.add_argument('--out', default=None, help='default: results/flockenblume/k<k>')
    p.add_argument('--draws', nargs='+', type=int, default=[1, 2, 3])
    p.add_argument('--num_workers', type=int, default=16)
    g = p.add_argument_group('prepare')
    g.add_argument('--data_root', default=DATA_ROOT, help='the site: <root>/<train|test|val>/<images|masks_prep>')
    g.add_argument('--new_value', type=int, default=None, help='pixel value of the new species in the masks '
                   '(default: the one value that is not 0-6, 254 or 255)')
    g.add_argument('--ignore_values', nargs='*', type=int, default=[], help='further mask values to ignore')
    g.add_argument('--min_px', type=int, default=1, help='pixels of the species a training tile needs')
    g.add_argument('--force', action='store_true', help='replace existing tile lists with other content')
    g = p.add_argument_group('run / table')
    g.add_argument('--k', nargs='+', type=int, default=[10], help='tiles of the new species (prepare: several)')
    g.add_argument('--flights', nargs='+', default=None, help='only these flights')
    g.add_argument('--backbone', default='pc24', help='frozen backbone of the heads: pc24 or dinov2')
    g.add_argument('--head_variants', nargs='*', default=HEAD_VARIANTS, choices=HEAD_VARIANTS + ['full'])
    g.add_argument('--ft_variants', nargs='*', default=FT_VARIANTS, choices=FT_VARIANTS + ['full'])
    g.add_argument('--no_received', action='store_true', help='do not score the received model (k = 0)')
    g.add_argument('--base_run', default=BASE_RUN, help='run dir of the received model the fine-tuning starts from')
    g.add_argument('--base_logs', default=G + '/lightning_logs')
    g.add_argument('--no_save_unet', action='store_true', help='do not keep the fine-tuned U-Nets (~110 MB each)')
    g.add_argument('--epochs', type=int, default=30, help='steps = epochs x ceil(n_bgknown / batch)')
    g.add_argument('--lr', type=float, default=1e-3, help='head: AdamW lr')
    g.add_argument('--ft_lr', type=float, default=5e-5, help='fine-tuning: encoder lr')
    g.add_argument('--ft_head_lr', type=float, default=5e-4, help='fine-tuning: decoder and head lr')
    g.add_argument('--window', type=int, default=512, help='sliding window of the ViT at test time')
    g.add_argument('--ddof', type=int, default=1, help='table: ddof of the std over the draws')
    g.add_argument('--dry_run', action='store_true', help='CPU: check the lists against the folders, no training')
    g.add_argument('--max_steps', type=int, default=None, help='smoke test: cap the training steps')
    g.add_argument('--max_test_batches', type=int, default=None, help='smoke test: cap the test pass')
    args = p.parse_args()
    if args.mode != 'prepare':
        if len(args.k) != 1:
            raise SystemExit('run / table take one --k')
        args.k = args.k[0]
        args.out = args.out or f'results/flockenblume/k{args.k}'
    {'prepare': prepare, 'run': run, 'table': table}[args.mode](args)


if __name__ == '__main__':
    main()
