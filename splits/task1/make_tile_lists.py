"""Tile lists of the task 1 tables (site adaption), see splits/task1/README.md.

For every cell (one flight per held-out site) and draw d = 1, 2, 3:
  - 10 tiles of the flight, numpy seed d: the same rarest-first walk as a cover draw,
    stopped at 10 tiles in total. A species with fewer than 10 tiles is skipped, so the
    rarest species that has 10 fills the draw. This is the k10 training set.
  - 10 background-only tiles of that same flight, RandomState(d), disjoint from the cover.
  - from the fold's training sites: 200 background-only tiles and up to 50 tiles per
    species, RandomState(d). Same extras for every flight of the fold.
Reads stats_imagewise.csv and configs/data/split_cv<n>.yaml. Run from the repo root:

    python splits/task1/make_tile_lists.py [--out splits/task1]
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import yaml

G = '/zfs/ai4good/groups/neophytes'
SP = ['B_davidii', 'R_typhina', 'R_japonica', 'B_orientalis', 'S_inaequidens', 'A_altissima']
# One flight per held-out site. cv3 keeps the flights already studied; the others follow
# task 2 where the site appears there (Aarau_1_1, Aarau_2_2, Sion_1_1, Rueti_1_1).
CELLS = [('cv1', 'Arlesheim_1_1'), ('cv1', 'Dietikon_1_2'), ('cv1', 'Basel_3_1'), ('cv1', 'Aarau_1_1'),
         ('cv2', 'Aarau_3_1'), ('cv2', 'Olten_1_2'), ('cv2', 'Aarau_2_2'), ('cv2', 'Ardon_3_1'),
         ('cv3', 'Dornach_1_1'), ('cv3', 'Rivera_1_1'), ('cv3', 'Basel_2_3'), ('cv3', 'Waltenschwil_1_1'),
         ('cv4', 'Sion_1_1'), ('cv4', 'Rivera_2_2'), ('cv4', 'Dornach_2_2'), ('cv4', 'Ardon_1_2'),
         ('cv5', 'Chamoson_1_1'), ('cv5', 'Ardon_2_1'), ('cv5', 'Basel_4_3'), ('cv5', 'Rueti_1_1')]
site = lambda flight: re.sub(r'_\d+$', '', flight)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='splits/task1')
    out = ap.parse_args().out

    st = pd.read_csv(G + '/data/Neophytes/stats_imagewise.csv')
    st['name'] = st['img_path'].map(os.path.basename)
    if st['name'].duplicated().any():
        raise RuntimeError('tile file names are not unique in stats_imagewise.csv')
    st['folder'] = st['img_path'].map(lambda p: os.path.normpath(os.path.dirname(os.path.dirname(p))))
    valid = st[['background_px'] + [s + '_px' for s in SP]].sum(axis=1) > 0
    path = dict(zip(st['name'], st['img_path']))

    def pool(flight):
        """The flight's tiles in NeophyteDataset order (folders train, test, val; sorted names)."""
        d = st[(st['site'] == flight) & valid].copy()
        d['o'] = d['split'].map({'train': 0, 'test': 1, 'val': 2})
        return d.sort_values(['o', 'name']).set_index('name')

    def cover(d, seed, k=10):
        """10 tiles in total, numpy seed = draw. Species with fewer than k tiles are skipped,
        and the walk stops once k tiles are chosen, so the rarest qualifying species fills them."""
        np.random.seed(seed)
        has = {c: d[c + '_px'] > 0 for c in SP}
        n_pool = {c: int(h.sum()) for c, h in has.items()}
        order = d.sample(frac=1.0).index
        sel = []
        for c in sorted(SP, key=lambda c: n_pool[c]):
            if len(sel) >= k or n_pool[c] < k:
                continue
            n = int(has[c].loc[sel].sum()) if sel else 0
            for i in order:
                if len(sel) >= k or n >= k:
                    break
                if has[c].loc[i] and i not in sel:
                    sel.append(i)
                    n += 1
        if len(sel) != k:
            raise RuntimeError(f'{len(sel)} cover tiles, need {k}')
        return sel, n_pool

    def local_bg(d, cov, seed, k=10):
        """10 background-only tiles of this flight, not in the cover. RandomState(seed)."""
        rng = np.random.RandomState(seed)
        cand = np.array([n for n in d.index if n not in set(cov) and d.loc[n, 'only_background'] == 1])
        if len(cand) < k:
            raise RuntimeError(f'{len(cand)} background-only tiles outside the cover, need {k}')
        return list(rng.choice(cand, k, replace=False))

    def source_folders(fold):
        n = int(fold[-1])
        folders = [os.path.normpath(p) for p in
                   yaml.safe_load(open(f'configs/data/split_cv{n}.yaml'))['image_dir']['train']]
        held = {site(p.split(os.sep)[-2]) for p in
                yaml.safe_load(open(f'configs/data/split_cv{n}.yaml'))['image_dir']['test']}
        assert not any(site(f.split(os.sep)[-2]) in held for f in folders), fold
        return folders

    def extras(folders, seed, replay_k=50, bg_k=200):
        """Up to 50 tiles per species, then 200 background-only. RandomState(seed)."""
        src = pd.concat([st[(st['folder'] == f) & valid].sort_values('name') for f in folders],
                        ignore_index=True)
        rng = np.random.RandomState(seed)
        sel = np.zeros(len(src), bool)

        def draw(mask, k):
            idx = np.flatnonzero(mask)
            return idx if len(idx) <= k else np.sort(rng.choice(idx, k, replace=False))

        for s in SP:
            sel[draw((src[s + '_px'] > 0).to_numpy(), replay_k)] = True
        known = src['name'][sel].tolist()
        bg = src['name'][draw((src['only_background'] == 1).to_numpy(), bg_k)].tolist()
        return known, bg

    draws, known_rows, bg_rows, log = [], [], [], []
    for fold in dict.fromkeys(f for f, _ in CELLS):
        folders = source_folders(fold)
        held = {site(fl) for fd, fl in CELLS if fd == fold}
        assert not any(site(f.split(os.sep)[-2]) in held for f in folders), fold
        for d in (1, 2, 3):
            kn, bg = extras(folders, d)
            assert len(bg) == 200, (fold, d, len(bg))
            assert not (set(kn) & set(bg)), fold
            bg_rows += [(d, fold, path[n]) for n in sorted(bg)]
            for n in sorted(kn):
                sp = [c for c in SP if st.loc[st['name'] == n, c + '_px'].iloc[0] > 0]
                known_rows.append((d, fold, ','.join(sp), path[n]))
            log.append(f'# extras {fold} draw {d}: {len(bg)} background-only, {len(kn)} known-species tiles')

    for d in (1, 2, 3):
        for fold, fl in CELLS:
            pl = pool(fl)
            if len(pl) == 0:
                raise RuntimeError(f'no tiles for {fl}')
            cov, n_pool = cover(pl, d)
            bg = local_bg(pl, cov, d)
            assert not (set(cov) & set(bg))
            drawn = [c for c in SP if any(pl.loc[n, c + '_px'] > 0 for n in cov)]
            log.append(f'# draw {d} {fold} {fl}: {len(cov)} tiles, species on them: {drawn}, '
                       f'{int((pl["only_background"] == 1).sum())} background-only in the flight')
            draws += [(d, fold, fl, 'cover', path[n]) for n in cov]
            draws += [(d, fold, fl, 'bg', path[n]) for n in sorted(bg)]

    head = ('# Task 1 tile lists (written by splits/task1/make_tile_lists.py; see splits/task1/README.md).\n'
            '# Draw d = 1, 2, 3 everywhere. Tile paths relative to the repo root, as in stats_imagewise.csv.\n')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'draws_k10.txt'), 'w') as f:
        f.write(head + '# set=cover: the k10 training set, 10 tiles in total (rarest species with >= 10 tiles\n'
                '#   fills the draw, numpy seed d). A later species is included only on a shared tile.\n'
                '# set=bg: 10 background-only tiles of the same flight, RandomState(d), not in the cover.\n'
                '# Score on the rest of the flight minus BOTH of these sets.\n'
                + '\n'.join(l for l in log if l.startswith('# draw')) + '\n'
                'draw\tfold\tflight\tset\ttile\n')
        f.writelines('\t'.join(map(str, r)) + '\n' for r in draws)
    with open(os.path.join(out, 'known_species_tiles.txt'), 'w') as f:
        f.write(head + '# Up to 50 tiles per species from the fold\'s training sites, RandomState(d).\n'
                '# Same set for every flight of the fold. Not used by k10 or + Background.\n'
                + '\n'.join(l for l in log if 'extras' in l) + '\n'
                'draw\tfold\tspecies_in_tile\ttile\n')
        f.writelines('\t'.join(map(str, r)) + '\n' for r in known_rows)
    with open(os.path.join(out, 'background_tiles.txt'), 'w') as f:
        f.write(head + '# 200 background-only tiles from the fold\'s training sites, RandomState(d).\n'
                '# These are not the 10 local background tiles (those are set=bg in draws_k10.txt).\n'
                'draw\tfold\ttile\n')
        f.writelines('\t'.join(map(str, r)) + '\n' for r in bg_rows)
    print('\n'.join(log))
    print(len(draws), 'draw rows,', len(known_rows), 'known rows,', len(bg_rows), 'background rows')


if __name__ == '__main__':
    main()
