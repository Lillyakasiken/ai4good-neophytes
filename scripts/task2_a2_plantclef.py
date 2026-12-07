"""Task 2 final tables, A2: the PlantCLEF ablation (splits/task2/README.md).

A new species is labelled on 10 tiles of one flight at a site the model never saw. Here the
model is a frozen PlantCLEF ViT with a linear head (BatchNorm + 1x1 conv, 7 classes), trained
from scratch on exactly the tiles of splits/task2/ that the fine-tuning runs of table A1 use
(scripts/task2_a1_jobs.py on main):

    k10      the 10 tiles of the new species (draws_k10.txt, set=new)
    bg       + the 200 background-only tiles of the base's source sites
    bgknown  + up to 50 tiles per known species of the source sites

12 cells (species x flight) x 3 draws x 3 variants = 108 heads. Same in every variant, as in
A1: all labels kept, steps = 30 x ceil(n_bgknown / 8) at batch 8, training seed = draw, the
inverse_image sampler (lift 0.15, background-only tiles 10% of the draws). Head recipe of
`fewshot_probe.py adapt`: AdamW 1e-3, cosine, focal loss, 512 crops.

Scored as A1: every tile of the flight (train, test and val folders) minus the cover tiles of
that draw (draws_k10.txt, set=cover); F1 / P / R of the new species from the flight's
confusion matrix. One pass per flight scores the heads of all three draws, each on the tiles
of its own draw.

    python scripts/task2_a2_plantclef.py run --dry_run          # CPU: the tiles of every head
    python scripts/task2_a2_plantclef.py run                    # GPU: train + score, then the table
    python scripts/task2_a2_plantclef.py table                  # CPU: table_a2.md + cells.csv

`run` resumes: a saved head is not trained again, a fully scored flight is skipped.
`--received` also scores the received model of the fold that holds the site out (~30 GiB
instead of ~12 GiB); without it the Received column is read from the A1 queue (--a1_queue),
which scored it on the same tiles. `table` checks that: the reference pixels per class of our
passes must equal those of the A1 passes.
Queue: scripts/queues/queue_2026-12-07_task2_a2.sh. Run from the repo root.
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

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

G = '/zfs/ai4good/groups/neophytes'
VARIANTS = ['k10', 'bg', 'bgknown']
A1_VARIANTS = ['k10', 'bg', 'bgknown', 'frz']
A1_QUEUE = G + '/mzehnde/ai4good-neophytes-adaption/lightning_logs/queue_2026-12-06_task2_a1'
OLD_HEADS = 'results/fewshot/adapt/cv3_pc24_k10'  # the heads of 3 Dec: draw 1, bgknown, cv3 cells
TRAIN_DATA = 'neophytes_split_cv3_train_512'
TEST_DATA = 'neophytes_split_cv3_test'
# # received models (seed 42) per course fold, as scripts/task2_a1_jobs.py
RECEIVED = {'cv1': '20261013_180723.671148_np_cv1_Unet_mit_b2_512_s42',
            'cv2': '20261125_184139.184541_np_cv2_Unet_mit_b2_512_s42',
            'cv3': '20261013_002801.261406_np_cv3_Unet_mit_b2_512_s42',
            'cv4': '20261126_035444.196176_np_cv4_Unet_mit_b2_512_s42',
            'cv5': '20261126_125625.295202_np_cv5_Unet_mit_b2_512_s42'}
# # rows and headers of the tables in docs/handover_task2_final_tables.md
SPECIES = {'B_davidii': 'B. davidii', 'R_typhina': 'R. typhina', 'S_inaequidens': 'S. inaequidens',
           'A_altissima': 'A. altissima', 'R_japonica': 'R. japonica', 'B_orientalis': 'B. orientalis'}
HEADER = {'k10': '10 tiles', 'bg': '+ Background', 'bgknown': '+ Bg & known',
          'frz': 'Frozen encoder (+ Bg & known)'}


# =============================================================================
# tile lists
# =============================================================================

def read_rows(path):
    with open(path) as f:
        rows = [line.rstrip('\n').split('\t') for line in f if line.strip() and not line.startswith('#')]
    return rows[1:]  # header


def site(flight):
    return re.sub(r'_\d+$', '', flight)


def flight_of_dir(folder):
    """``../data/Neophytes/2024/Basel_2_3/train`` -> ``Basel_2_3``."""
    return os.path.normpath(folder).split(os.sep)[-2]


def load_cells(splits, k=10):
    """({(species, flight, draw): {variant: [tile paths]}}, {(flight, draw): [cover tiles]})."""
    new, cover, bg, known = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for d, fl, sp, s, t in read_rows(os.path.join(splits, f'draws_k{k}.txt')):
        (new[(sp, fl, int(d))] if s == 'new' else cover[(fl, int(d))]).append(os.path.normpath(t))
    for d, base, t in read_rows(os.path.join(splits, 'background_tiles.txt')):
        bg[(base, int(d))].append(os.path.normpath(t))
    for d, base, _, t in read_rows(os.path.join(splits, 'known_species_tiles.txt')):
        known[(base, int(d))].append(os.path.normpath(t))
    sets = {}
    for (sp, fl, d), tiles in new.items():
        s = {'k10': tiles, 'bg': tiles + bg[(sp, d)], 'bgknown': tiles + bg[(sp, d)] + known[(sp, d)]}
        assert len(tiles) == k and bg[(sp, d)] and known[(sp, d)], (sp, fl, d)
        assert all(len(set(ts)) == len(ts) for ts in s.values()), (sp, fl, d)
        assert set(tiles) <= set(cover[(fl, d)]), (sp, fl, d)  # the 10 tiles are never scored
        sets[(sp, fl, d)] = s
    return sets, dict(cover)


def flight_folds():
    """{site: course fold that holds it out} (test folders of configs/data/split_cv<n>.yaml)."""
    import yaml
    fold_of = {}
    for n in range(1, 6):
        with open(f'configs/data/split_cv{n}.yaml') as f:
            for p in yaml.safe_load(f)['image_dir']['test']:
                fold_of.setdefault(site(flight_of_dir(p)), f'cv{n}')
    return fold_of


def n_steps(sets, epochs, batch):
    return epochs * math.ceil(len(sets['bgknown']) / batch)


def check_against_a1(sets, cover, a1_queue, epochs=30, batch=8):
    """The training sets, cover draws and steps of the A1 job list must be ours. Returns a
    line for the log; raises on any difference."""
    jobs = os.path.join(a1_queue or '', 'jobs.tsv')
    if not os.path.isfile(jobs):
        return f'A1 job list not readable ({jobs}): tiles not compared with A1'
    read = lambda p: {os.path.normpath(line.strip()) for line in open(p) if line.strip()}
    n_sets = n_cover = 0
    for row in read_rows_with_header(jobs):
        d, fl = int(row['draw']), row['flight']
        excl = read(os.path.join(a1_queue, 'excl', os.path.basename(row['excl'])))
        if excl != set(cover[(fl, d)]):
            raise ValueError(f'cover draw of {fl} d{d} differs from the A1 queue')
        if row['kind'] != 'ft':
            n_cover += 1
            continue
        ours = sets[(row['species'], fl, d)]
        v = 'bgknown' if row['variant'] == 'frz' else row['variant']
        if read(os.path.join(a1_queue, 'tiles', os.path.basename(row['tiles']))) != set(ours[v]):
            raise ValueError(f"training set of {row['job']} differs from the A1 queue")
        if int(row['steps']) != n_steps(ours, epochs, batch):
            raise ValueError(f"steps of {row['job']}: A1 {row['steps']}, ours {n_steps(ours, epochs, batch)}")
        n_sets += row['variant'] != 'frz'
    if n_sets != 3 * len(sets):
        raise ValueError(f'the A1 job list has {n_sets} training sets, ours {3 * len(sets)}')
    return (f'identical to the A1 job list: {n_sets} training sets, their steps, and {n_cover} cover draws '
            f'({a1_queue})')


def read_rows_with_header(path):
    with open(path) as f:
        rows = [line.rstrip('\n').split('\t') for line in f if line.strip()]
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def rows_of(index_paths, tiles, what):
    """Boolean mask of the listed tiles in a dataset (full normalised paths); every listed
    tile must be there exactly once."""
    mask = np.isin(index_paths, list(tiles))
    if int(mask.sum()) != len(set(tiles)) or len(set(index_paths[mask])) != int(mask.sum()):
        raise ValueError(f'{what}: {int(mask.sum())} of the {len(set(tiles))} listed tiles found in the folders')
    return mask


# =============================================================================
# training + scoring
# =============================================================================

def cached(predict):
    """predict(batch), computed once per batch (the received model is scored for 3 draws)."""
    c = {}

    def f(batch):
        if c.get('id') is not batch:
            c.update(id=batch, out=predict(batch))
        return c['out']
    return f


def score_rest(predictors, draw_of, cover, loader, num_classes, ignore_index, device='cuda', max_batches=None):
    """One pass over every tile of the flight. Each predictor is scored on the tiles that are
    not in the cover draw of its own draw: draw_of {name: draw}, cover {draw: set of paths}.
    Returns ({name: confusion matrix}, {draw: scored tiles})."""
    import torch
    from tqdm import tqdm
    from fewshot_probe import Scorer

    scorers = {name: Scorer(num_classes, ignore_index, device, ap_classes=[]) for name in predictors}
    n_scored = {d: 0 for d in sorted(set(draw_of.values()))}
    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, desc='Scoring', mininterval=60)):
            if max_batches is not None and i >= max_batches:
                break
            target = batch['mask'].to(device).long()
            paths = [os.path.normpath(p) for p in batch['name']]
            keep = {d: [j for j, p in enumerate(paths) if p not in cover[d]] for d in n_scored}
            for d in n_scored:
                n_scored[d] += len(keep[d])
            for name, predict in predictors.items():
                idx = keep[draw_of[name]]
                if not idx:
                    continue
                probs = predict(batch)
                scorers[name].update(probs[idx], target[idx], ['flight'] * len(idx))
    k = num_classes
    return {name: s.conf.view(k, k).cpu().numpy() for name, s in scorers.items()}, n_scored


def train_head(backbone, pool, sel, cfg, steps, seed, args, name):
    """A linear head on the listed tiles, with the loader of the A1 fine-tuning runs: the
    inverse_image sampler over the set, len(set) draws per pass, batch 8."""
    from pytorch_lightning import seed_everything
    from torch.utils.data import DataLoader, WeightedRandomSampler
    from fewshot_probe import fit_head, subset_dataset

    seed_everything(seed, workers=True)
    train = subset_dataset(pool, sel)
    if cfg.weighted_sampling:
        train.sample_weights = train.calculate_sample_weights(
            weighted_sampling=cfg.weighted_sampling, cap_quantile=None, lift_quantile=cfg.lift_quantile,
            bg_fraction=cfg.bg_fraction, min_strat_images=cfg.min_strat_images)
        sampling = dict(sampler=WeightedRandomSampler(train.sample_weights, len(train), replacement=True))
    else:
        sampling = dict(shuffle=True)
    # # persistent workers: the 10-tile set is passed over ~900 times
    loader = DataLoader(train, batch_size=cfg.batch_size_train, num_workers=args.num_workers, drop_last=False,
                        persistent_workers=args.num_workers > 0, **sampling)
    head = fit_head(backbone, loader, len(cfg.classes), cfg.ignore_index, steps, args.lr, name)
    return head, [os.path.basename(p) for p in train.image_files]


def received_ckpt(fold, logs):
    paths = sorted(glob.glob(os.path.join(logs, RECEIVED[fold], 'checkpoints', 'best_epoch=*.ckpt')))
    if len(paths) != 1:
        raise FileNotFoundError(f'{len(paths)} best checkpoints of the received {fold} model under {logs}')
    return paths[0]


def run(args):
    import torch
    from omegaconf import open_dict
    from torch.utils.data import DataLoader

    import fewshot_probe as fp
    from datasets.neophyte_dataset import NeophyteDataset
    from utils.transform_utils import get_transforms

    sets, cover = load_cells(args.splits)
    cfg = fp.compose_cfg([f'data={TRAIN_DATA}']).data
    species = fp.species_classes(cfg.classes)
    print(check_against_a1(sets, cover, args.a1_queue, args.epochs, cfg.batch_size_train), flush=True)
    fold_of = flight_folds()
    cells = sorted((sp, fl, d) for sp, fl, d in sets
                   if d in args.draws and (not args.flights or fl in args.flights)
                   and (not args.species or sp in args.species))
    if not cells:
        raise SystemExit('no cell left with these --flights / --species / --draws')
    flights = sorted({fl for _, fl, _ in cells}, key=lambda f: (fold_of[site(f)] != 'cv3', f))
    smoke = bool(args.max_steps or args.max_test_batches)
    cv3_train = [os.path.normpath(str(p)) for p in cfg.image_dir.train]
    print(f'{len(cells) * len(args.variants)} heads: {len({c[:2] for c in cells})} cells x draws {args.draws} x '
          f'{args.variants}; flights {flights}', flush=True)

    backbone = probe = None
    if not args.dry_run:
        os.makedirs(args.out, exist_ok=True)
        backbone = fp.build_backbone(args.backbone).cuda().eval().requires_grad_(False)
        probe = fp.ProbePredictor(backbone, args.window)

    for fl in flights:
        fl_cells = [(sp, d) for sp, f, d in cells if f == fl]
        draws = sorted({d for _, d in fl_cells})
        names = {(sp, d, v): f'{sp}_{fl}_d{d}_{v}' for sp, d in fl_cells for v in args.variants}
        ref_names = {d: f'received_{fl}_d{d}' for d in draws} if args.received else {}
        done = lambda n: os.path.exists(os.path.join(args.out, n + '.json'))
        if not args.dry_run and not smoke and all(map(done, [*names.values(), *ref_names.values()])):
            print(f'{fl}: every head scored, skipped', flush=True)
            continue

        sp0, d0 = fl_cells[0]
        flight_root = os.path.dirname(os.path.dirname(os.path.dirname(sets[(sp0, fl, d0)]['k10'][0])))
        if os.path.basename(flight_root) != fl:
            raise ValueError(f'the tiles of {fl} are listed under {flight_root}')
        flight_dirs = [os.path.join(flight_root, s) for s in ('train', 'test', 'val')
                       if os.path.isdir(os.path.join(flight_root, s))]

        # # test tiles: the whole flight; the cover tiles of a draw are left out per head
        ref_model = ref_path = None
        if ref_names and not args.dry_run:
            try:
                from models.semseg_plm import SegmentationModel
                ref_path = received_ckpt(fold_of[site(fl)], args.received_logs)
                ref_model = SegmentationModel.load_from_checkpoint(ref_path, weights_only=False, map_location='cpu')
                ref_model.set_patch_2_img_size(False)  # whole tiles, as test.py
                ref_model = ref_model.cuda().eval()
            except Exception as e:  # the table then takes Received from the A1 queue
                print(f'{fl}: RECEIVED MODEL NOT SCORED ({type(e).__name__}: {e})', flush=True)
                ref_model, ref_names = None, {}
        td = fp.compose_cfg([f'data={TEST_DATA}']).data
        td.load_auxiliary = False
        td.load_dsm = td.load_dtm = td.load_ndsm = ref_model is not None and 'ndsm' in ref_model.in_channels
        with open_dict(td):
            td.image_dir.test = flight_dirs
        dm = fp.make_datamodule(td, args.num_workers, train=False)
        dm.setup('test')
        tdf = dm.test_dataset.stats_df
        t_paths = np.array([os.path.normpath(p) for p in tdf.index])
        in_cover = {d: rows_of(t_paths, cover[(fl, d)], f'cover draw of {fl} d{d}') for d in draws}
        for d in draws:
            print(f'{fl} d{d} (received: {fold_of[site(fl)]}): {len(t_paths)} tiles in {len(flight_dirs)} folders, '
                  f'{int(in_cover[d].sum())} cover tiles left out, {int((~in_cover[d]).sum())} scored', flush=True)

        # # training pool: the cv3 training folders + the flight; the lists pick the tiles.
        # # No nodata filter: the lists are exact.
        pool_dirs = cv3_train + [p for p in map(os.path.normpath, flight_dirs) if p not in cv3_train]
        pool = NeophyteDataset(pool_dirs, cfg.classes,
                               transform=get_transforms(cfg.train_transforms, cfg.transforms_additional_targets),
                               dataset_stats=cfg.dataset_stats, value_mapping=cfg.value_mapping,
                               ignore_index=cfg.ignore_index, max_nodata_frac=None)
        p_paths = np.array([os.path.normpath(p) for p in pool.stats_df.index])

        heads, meta_of = {}, {}
        for sp, d in fl_cells:
            c = species[sp]
            s = sets[(sp, fl, d)]
            steps = n_steps(s, args.epochs, cfg.batch_size_train)
            has_sp = (pool.stats_df[f'{sp}_px'] > 0).to_numpy()
            n_with = int((rows_of(p_paths, s['k10'], f'{sp} {fl} d{d} k10') & has_sp).sum())
            n_rest = int(((tdf[f'{sp}_px'] > 0).to_numpy() & ~in_cover[d]).sum())
            sel = {v: rows_of(p_paths, s[v], f'{sp} {fl} d{d} {v}') for v in args.variants}
            print(f"  {sp} d{d}: tiles found " + ', '.join(f'{v} {int(m.sum())}' for v, m in sel.items())
                  + f'; {n_with} of the 10 with the species; {steps} steps; scored tiles with the species: {n_rest}',
                  flush=True)
            if n_with == 0 or n_rest == 0:
                raise ValueError(f'{sp} at {fl} d{d}: {n_with} training and {n_rest} scored tiles with the species')
            for v in args.variants:
                name = names[(sp, d, v)]
                meta = dict(new_species=sp, new_class=c, flight=fl, draw=d, seed=d, variant=v, k=10,
                            backbone=args.backbone, method=f'a2_{args.backbone}', n_new_tiles=n_with,
                            n_train_tiles=int(sel[v].sum()), rest_tiles_with_species=n_rest,
                            received_fold=fold_of[site(fl)], splits=args.splits, test_data=TEST_DATA)
                if args.dry_run:
                    continue
                path = None if smoke else fp.find_saved_head([args.out], name)
                loaded = fp.load_head(path, backbone, args.backbone) if path else None
                if loaded is not None:
                    heads[name], meta = loaded[0], dict(loaded[1], head=path)
                    print(f'{name}: head loaded from {path}', flush=True)
                else:
                    start = time.time()
                    heads[name], train_tiles = train_head(backbone, pool, sel[v], cfg,
                                                          min(steps, args.max_steps or steps), d, args, name)
                    meta.update(steps=min(steps, args.max_steps or steps), lr=args.lr, epochs=args.epochs,
                                batch_size=cfg.batch_size_train, num_classes=len(cfg.classes),
                                train_minutes=round((time.time() - start) / 60, 2), train_tiles=train_tiles)
                    if not smoke:
                        torch.save({'state_dict': heads[name].state_dict(), 'info': meta},
                                   os.path.join(args.out, f'{name}_head.pt'))
                meta_of[name] = meta
        if args.dry_run:
            continue

        # # one pass over the flight: every head of its cells and draws (+ the received model)
        predictors = {name: probe(h) for name, h in heads.items()}
        draw_of = {name: m['draw'] for name, m in meta_of.items()}
        if ref_model is not None:
            def ref_predict(batch, model=ref_model):
                inputs, aux = model.prepare_inputs(batch)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    return model(inputs.cuda(non_blocking=True), aux.cuda() if aux is not None else None)
            ref_predict = cached(ref_predict)
            for d, name in ref_names.items():
                predictors[name], draw_of[name] = ref_predict, d
                meta_of[name] = dict(method='received', reference=True, flight=fl, draw=d, ckpt=ref_path,
                                     received_fold=fold_of[site(fl)], test_data=TEST_DATA)
        loader = DataLoader(dm.test_dataset, batch_size=td.batch_size_test, shuffle=False,
                            num_workers=args.num_workers)
        start = time.time()
        confs, n_scored = score_rest(predictors, draw_of, {d: set(cover[(fl, d)]) for d in draws}, loader,
                                     len(td.classes), td.ignore_index, max_batches=args.max_test_batches)
        print(f'{fl}: {len(predictors)} predictors scored in {(time.time() - start) / 60:.0f} min', flush=True)
        for name, conf in confs.items():
            s = fp.class_scores(conf)
            r = dict(meta_of[name], conf=conf.tolist(), rest_ref_px=conf.sum(1).tolist(),
                     n_scored_tiles=n_scored[draw_of[name]], F1=s['F1'], Precision=s['Precision'],
                     Recall=s['Recall'])
            c = r.get('new_class')
            if c is not None:
                r.update(rest_f1=s['F1'][c], rest_precision=s['Precision'][c], rest_recall=s['Recall'][c])
                print(f"{name}: rest of flight F1 {r['rest_f1']:.3f} (P {r['rest_precision']:.3f}, "
                      f"R {r['rest_recall']:.3f})", flush=True)
            fp.write_json(os.path.join(args.out, f'{name}.json'), r)
        del heads, predictors, ref_model
        torch.cuda.empty_cache()
    if not args.dry_run and not smoke:
        table(args)


# =============================================================================
# tables
# =============================================================================

def a1_results(a1_queue):
    """Confusion matrices of the A1 queue: ({(flight, draw): received}, {(species, flight,
    draw, variant): fine-tune}), each on the rest of the flight."""
    received, ft = {}, {}
    jobs, mapping = os.path.join(a1_queue or '', 'jobs.tsv'), os.path.join(a1_queue or '', 'map.txt')
    if not (os.path.isfile(jobs) and os.path.isfile(mapping)):
        return received, ft
    scored = {}
    for line in open(mapping):
        if len(line.split()) == 3:
            job, run_name, test_dir = line.split()
            scored[job] = os.path.join(os.path.dirname(a1_queue), run_name, test_dir, 'quantitative',
                                       'metrics_semseg_site.json')
    for row in read_rows_with_header(jobs):
        fl, d = row['flight'], int(row['draw'])
        path = scored.get(row['job'] if row['kind'] == 'received' else 'rest_' + row['job'])
        if path is None or not os.path.isfile(path):
            continue
        with open(path) as f:
            sites = json.load(f)
        if fl not in sites:
            continue
        conf = np.asarray(sites[fl]['conf'])
        if row['kind'] == 'received':
            received[(fl, d)] = conf
        else:
            ft[(row['species'], fl, d, row['variant'])] = conf
    return received, ft


def table(args):
    """table_a2.md and cells.csv in --out: table A2 in the layout of the handover (+ A1 and
    table B from the A1 queue when it is readable)."""
    import pandas as pd
    import fewshot_probe as fp

    sets, cover = load_cells(args.splits)
    species = fp.species_classes(fp.compose_cfg([f'data={TRAIN_DATA}']).data.classes)
    expected = sorted(sets)
    ours, ours_ref_px, own_received = {}, {}, {}
    for path in sorted(glob.glob(os.path.join(args.out, '*.json'))):
        with open(path) as f:
            r = json.load(f)
        if r.get('reference'):
            own_received[(r['flight'], r['draw'])] = np.asarray(r['conf'])
        elif 'variant' in r and 'conf' in r:
            ours[(r['new_species'], r['flight'], r['draw'], r['variant'])] = np.asarray(r['conf'])
            ours_ref_px.setdefault((r['flight'], r['draw']), r['rest_ref_px'])
    a1_received, a1_ft = a1_results(args.a1_queue)
    received = own_received or a1_received
    received_src = ('our pass (--received)' if own_received else f'the A1 queue ({args.a1_queue})'
                    if a1_received else 'missing')

    rows = []
    def add(column, sp, fl, d, conf):
        s, c = fp.class_scores(conf), species[sp]
        rows.append(dict(column=column, species=sp, flight=fl, draw=d, F1=s['F1'][c],
                         P=s['Precision'][c], R=s['Recall'][c]))
    for sp, fl, d in expected:
        if (fl, d) in received:
            add('Received', sp, fl, d, received[(fl, d)])
        for v in VARIANTS:
            if (sp, fl, d, v) in ours:
                add(f'A2 {v}', sp, fl, d, ours[(sp, fl, d, v)])
        for v in A1_VARIANTS:
            if (sp, fl, d, v) in a1_ft:
                add(f'A1 {v}', sp, fl, d, a1_ft[(sp, fl, d, v)])
    df = pd.DataFrame(rows, columns=['column', 'species', 'flight', 'draw', 'F1', 'P', 'R'])
    os.makedirs(args.out, exist_ok=True)
    df.to_csv(os.path.join(args.out, 'cells.csv'), index=False)

    def column(col, metric):
        """({species: mean over its sites and the draws}, mean of species, std over the
        draws of the per-draw mean of species, cells x draws present)."""
        x = df[df['column'] == col]
        if x.empty:
            return {}, np.nan, np.nan, 0
        per = x.groupby(['species', 'draw'])[metric].mean()          # over the sites of the species
        per_draw = per.groupby('draw').mean()                         # mean of species, per draw
        std = per_draw.std(ddof=args.ddof) if len(per_draw) > args.ddof else np.nan
        return per.groupby('species').mean().to_dict(), per_draw.mean(), std, len(x)

    num = lambda v: '–' if v is None or not np.isfinite(v) else f'{v:.3f}'
    n_sites = {sp: len({fl for s, fl, _ in expected if s == sp}) for sp in SPECIES}

    def md(title, cols, metric='F1'):
        lines = [f'## {title}', '', '| Species | Sites | ' + ' | '.join(h for _, h in cols) + ' |',
                 '|---|---|' + '---|' * len(cols)]
        res = {c: column(c, metric) for c, _ in cols}
        for sp, label in SPECIES.items():
            cell = [num(res[c][0].get(sp)) + ('¹' if c == 'Received' and sp == 'R_typhina' else '') for c, _ in cols]
            lines.append(f'| *{label}* | {n_sites[sp]} | ' + ' | '.join(cell) + ' |')
        lines.append('| **Mean of species** | | ' + ' | '.join(f'{num(res[c][1])}±{num(res[c][2])}' for c, _ in cols)
                     + ' |')
        missing = [f'{h}: {res[c][3]}/{len(expected)}' for c, h in cols if res[c][3] != len(expected)]
        if missing:
            lines += ['', '**INCOMPLETE** (cells x draws present): ' + ', '.join(missing)]
        return lines + ['']

    a2_cols = [('Received', 'Received')] + [(f'A2 {v}', HEADER[v]) for v in VARIANTS]
    a1_cols = [('Received', 'Received')] + [(f'A1 {v}', HEADER[v]) for v in A1_VARIANTS]
    out = ['# Task 2, table A2: PlantCLEF ablation', '',
           f'Frozen PlantCLEF ViT ({args.backbone}) + linear head, trained on the tile sets of splits/task2. '
           'New-species score on the rest of the adapted flight (the flight minus the cover tiles of the draw). '
           'Per species: mean over its sites and the 3 draws. Mean of species: mean ± std over the 3 draws of '
           f'the per-draw mean of species (std with ddof = {args.ddof}).', '',
           f'Received: {received_src}.', '']
    out += md('Table A2: PlantCLEF ablation (F1)', a2_cols)
    out += ['¹ Received model of the fold that holds the site out (cv1, cv2, cv4, cv5), not cv3.', '']
    out += md('Table A2, precision', a2_cols, 'P') + md('Table A2, recall', a2_cols, 'R')

    # # same scored tiles as A1 <=> same reference pixels per class
    both = [key for key in ours_ref_px if key in a1_received]
    if both:
        same = sum(list(ours_ref_px[key]) == a1_received[key].sum(1).tolist() for key in both)
        out += [f'Scored tiles: the reference pixels per class equal those of the A1 passes in {same}/{len(both)} '
                'flight x draw passes' + ('.' if same == len(both) else ' — **DIFFERENT TILES SCORED, CHECK**.'), '']
    if own_received and a1_received:
        diff = [abs(fp.class_scores(own_received[key])['F1'][species[sp]]
                    - fp.class_scores(a1_received[key])['F1'][species[sp]])
                for sp, fl, d in expected for key in [(fl, d)] if key in own_received and key in a1_received]
        if diff:
            out += [f'Received model, our pass vs test.py of the A1 queue: max |ΔF1| {max(diff):.4f} over '
                    f'{len(diff)} cells x draws.', '']

    # # draw 1, bgknown, cv3 cells = the tiles, steps and seed of the heads of 3 Dec
    old = []
    for sp, fl, d in expected:
        path = os.path.join(args.old_heads, f'{sp}_{fl}_k10_s1.json')
        if d == 1 and (sp, fl, 1, 'bgknown') in ours and os.path.isfile(path):
            with open(path) as f:
                old.append((sp, fl, json.load(f)['rest_f1'],
                            fp.class_scores(ours[(sp, fl, 1, 'bgknown')])['F1'][species[sp]]))
    if old:
        out += ['## Sanity: draw 1, + Bg & known vs the heads of 3 Dec (same tiles, steps and seed)', '',
                '| Species | Flight | 3 Dec | now |', '|---|---|---|---|']
        out += [f'| *{SPECIES[sp]}* | {fl} | {a:.3f} | {b:.3f} |' for sp, fl, a, b in old]
        out += ['', f'Mean |Δ| {np.mean([abs(a - b) for _, _, a, b in old]):.3f} over {len(old)} cells.', '']

    cells = df.groupby(['species', 'flight', 'column'])['F1'].agg(['mean', 'std', 'count']).reset_index()
    order = [c for c, _ in a2_cols] + [f'A1 {v}' for v in A1_VARIANTS]
    out += ['## Per cell (F1, mean ± std over the draws)', '',
            '| Species | Flight | ' + ' | '.join(order) + ' |', '|---|---|' + '---|' * len(order)]
    for sp, fl in sorted({(sp, fl) for sp, fl, _ in expected}, key=lambda x: (list(SPECIES).index(x[0]), x[1])):
        vals = []
        for col in order:
            m = cells[(cells['species'] == sp) & (cells['flight'] == fl) & (cells['column'] == col)]
            vals.append('–' if m.empty else f"{num(m['mean'].iloc[0])}±{num(m['std'].iloc[0])}"
                        + ('' if int(m['count'].iloc[0]) == 3 else f" (n={int(m['count'].iloc[0])})"))
        out.append(f'| *{SPECIES[sp]}* | {fl} | ' + ' | '.join(vals) + ' |')
    out.append('')

    if a1_ft:
        out += md('Table A1: fine-tuning ablation (F1, from the A1 queue)', a1_cols)
        best = {}
        for tab, variants in (('A1', A1_VARIANTS), ('A2', VARIANTS)):
            means = {v: column(f'{tab} {v}', 'F1')[1] for v in variants}
            means = {v: m for v, m in means.items() if np.isfinite(m)}
            if means:
                best[tab] = max(means, key=means.get)
        if len(best) == 2:
            out += md('Table B: final comparison (F1; best variant = highest mean of species)',
                      [('Received', 'Received (ceiling)'),
                       (f"A1 {best['A1']}", f"Fine-tuning ({HEADER[best['A1']]})"),
                       (f"A2 {best['A2']}", f"PlantCLEF ({HEADER[best['A2']]})")])
    text = '\n'.join(out)
    print(text)
    with open(os.path.join(args.out, 'table_a2.md'), 'w') as f:
        f.write(text + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['run', 'table'])
    p.add_argument('--backbone', default='pc24', help='pc24 or dinov2 (fewshot_probe.build_backbone)')
    p.add_argument('--out', default=None, help='default: results/task2_a2/<backbone>')
    p.add_argument('--splits', default='splits/task2', help='the tile lists')
    p.add_argument('--draws', nargs='+', type=int, default=[1, 2, 3])
    p.add_argument('--variants', nargs='+', default=VARIANTS, choices=VARIANTS)
    p.add_argument('--flights', nargs='+', default=None, help='only these flights (two GPUs: split them)')
    p.add_argument('--species', nargs='+', default=None, help='only these new species')
    p.add_argument('--received', action='store_true', help='also score the received model of the fold')
    p.add_argument('--received_logs', default=G + '/lightning_logs', help='run dirs of the received models')
    p.add_argument('--a1_queue', default=A1_QUEUE, help="queue dir of the A1 runs (job list, scores)")
    p.add_argument('--old_heads', default=OLD_HEADS, help='table: the heads of 3 Dec for the sanity lines')
    p.add_argument('--ddof', type=int, default=1, help='table: ddof of the std over the draws')
    p.add_argument('--dry_run', action='store_true', help='CPU: check the lists against the folders, no training')
    p.add_argument('--epochs', type=int, default=30, help='steps = epochs x ceil(n_bgknown / batch)')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--window', type=int, default=512, help='sliding window of the ViT at test time')
    p.add_argument('--num_workers', type=int, default=16)
    p.add_argument('--max_steps', type=int, default=None, help='smoke test: cap the training steps')
    p.add_argument('--max_test_batches', type=int, default=None, help='smoke test: cap the test pass')
    args = p.parse_args()
    args.out = args.out or f'results/task2_a2/{args.backbone}'
    {'run': run, 'table': table}[args.mode](args)


if __name__ == '__main__':
    main()
