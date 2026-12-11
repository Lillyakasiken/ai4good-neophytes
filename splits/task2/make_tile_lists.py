"""Tile lists of the task 2 tables (species adaption), see splits/task2/README.md.

For every cell (new species x adapted flight) and draw d = 1, 2, 3:
  - the 10 tiles of the new species: joint "cover" draw of the flight with numpy seed d
    (each species with >= 10 tiles in the flight ends up in 10 drawn tiles, rarest first);
    the species' 10 are the drawn tiles that contain it. Seed 1 reproduces the draw of the
    first adaption runs (25 Nov); draw 1 of the 8 cv3 cells keeps the tiles of those runs.
  - the extras of the base: 50 tiles per known species + 200 background-only tiles of the
    base's source sites, RandomState(d) (rule of fewshot_probe.py adapt_selection, branch
    plantclef2024; taken from her head JSONs where they exist, otherwise replicated; the
    replication is checked against all of her sets).
Reads only stats_imagewise.csv, configs/data/split_cv3.yaml and her head JSONs. Run on the
node from the repo root:

    python splits/task2/make_tile_lists.py [--out splits/task2]
"""
import argparse
import os, re, glob, json
import numpy as np, pandas as pd, yaml

G = '/zfs/ai4good/groups/neophytes'
LILLY = G + '/zhixuan_li/ai4good-neophytes'
ap = argparse.ArgumentParser()
ap.add_argument('--out', default='splits/task2')
OUT = ap.parse_args().out
SP = ['B_davidii', 'R_typhina', 'R_japonica', 'B_orientalis', 'S_inaequidens', 'A_altissima']  # class order 1..6
# cells: cv3 held-out sites (received ceiling: cv3); R. typhina grows at no cv3 held-out site with >= 10 tiles,
# so its cells are at sites of other folds (received ceiling: the fold that holds the site out)
CELLS = [('B_davidii', 'Basel_2_3'), ('B_davidii', 'Rivera_1_1'), ('B_davidii', 'Dornach_1_1'),
         ('S_inaequidens', 'Basel_2_3'), ('A_altissima', 'Basel_2_3'), ('A_altissima', 'Dornach_1_1'),
         ('R_japonica', 'Waltenschwil_1_1'), ('B_orientalis', 'Dornach_1_1'),
         ('R_typhina', 'Aarau_1_1'), ('R_typhina', 'Aarau_2_2'), ('R_typhina', 'Sion_1_1'), ('R_typhina', 'Rueti_1_1')]
FLIGHTS = list(dict.fromkeys(f for _, f in CELLS))
site = lambda flight: re.sub(r'_\d+$', '', flight)

st = pd.read_csv(G + '/data/Neophytes/stats_imagewise.csv')
st['name'] = st['img_path'].map(os.path.basename)
st['folder'] = st['img_path'].map(lambda p: os.path.normpath(os.path.dirname(os.path.dirname(p))))
valid = st[['background_px'] + [s + '_px' for s in SP]].sum(axis=1) > 0   # NeophyteDataset drops the rest
path = dict(zip(st['name'], st['img_path']))
row = st.set_index('name')
species_in = lambda n: [c for c in SP if row.loc[n, c + '_px'] > 0]


def pool(flight):
    """The flight's tiles in NeophyteDataset order (folders train, test, val; sorted names)."""
    d = st[(st['site'] == flight) & valid].copy()
    d['o'] = d['split'].map({'train': 0, 'test': 1, 'val': 2})
    return d.sort_values(['o', 'name']).set_index('name')


def cover(d, seed, k=10):
    """select_few_shot_cover with numpy seed = pl_seed."""
    np.random.seed(seed)
    has = {c: d[c + '_px'] > 0 for c in SP}
    n_pool = {c: int(h.sum()) for c, h in has.items()}
    order = d.sample(frac=1.0).index
    sel = []
    for c in sorted(SP, key=lambda c: n_pool[c]):
        if n_pool[c] < k:
            continue
        n = int(has[c].loc[sel].sum())
        for i in order:
            if n >= k:
                break
            if has[c].loc[i] and i not in sel:
                sel.append(i); n += 1
    return sel


# --- Lilly's extras (fewshot_probe.py adapt_selection): source = the cv3 training folders (split_cv3.yaml
#     order, sorted names) without any site of the new species; RandomState(seed); 50 per known species in
#     class order, then 200 background-only ---
cv3_train = [os.path.normpath(p) for p in yaml.safe_load(open('configs/data/split_cv3.yaml'))['image_dir']['train']]
sites_with = {c: {site(f) for f in st.loc[st[c + '_px'] > 0, 'site']} for c in SP}


def extras(sp, seed, replay_k=50, bg_k=200):
    folders = [f for f in cv3_train if site(f.split(os.sep)[-2]) not in sites_with[sp]]
    src = pd.concat([st[(st['folder'] == f) & valid].sort_values('name') for f in folders])
    rng = np.random.RandomState(seed)
    sel = np.zeros(len(src), bool)

    def draw(mask, k):
        idx = np.flatnonzero(mask)
        return idx if len(idx) <= k else np.sort(rng.choice(idx, k, replace=False))
    for s in SP:
        if s != sp:
            sel[draw((src[s + '_px'] > 0).to_numpy(), replay_k)] = True
    sel[draw((src['only_background'] == 1).to_numpy(), bg_k)] = True
    return set(src['name'][sel])


lilly = {}
for f in glob.glob(LILLY + '/results/fewshot/adapt/cv3_pc24_k10/*_k10_s[123].json'):
    j = json.load(open(f))
    lilly[(j['new_species'], j['flight'], j['seed'])] = [os.path.basename(t) for t in j['train_tiles']]
lilly_extras = {}
for (sp, fl, d), tiles in lilly.items():
    lilly_extras.setdefault((sp, d), set()).add(frozenset(n for n in tiles if fl not in n))
for key, sets in lilly_extras.items():
    assert len(sets) == 1, key            # her extras depend only on the base (species) and the seed
    lilly_extras[key] = set(sets.pop())
    assert extras(*key) == lilly_extras[key], f'replication differs from Lilly for {key}'
print(f'replication of Lilly\'s extras: identical for all {len(lilly_extras)} existing sets')

draws, known, bg, log = [], [], [], []
for d in (1, 2, 3):
    for fl in FLIGHTS:
        pl = pool(fl)
        cov = cover(pl, d)
        draws += [(d, fl, '-', 'cover', path[n]) for n in cov]
        for sp, cfl in CELLS:
            if cfl != fl:
                continue
            cand = [n for n in pl.index if n in cov and row.loc[n, sp + '_px'] > 0]
            if (sp, fl, 1) in lilly and d == 1:        # draw 1 of the cv3 cells: the tiles of the 26 Nov runs
                new = [n for n in lilly[(sp, fl, 1)] if fl in n]
                assert set(new) <= set(cov) and len(new) == 10, (sp, fl)
            else:
                np.random.seed(d)
                new = list(pl.loc[cand].sample(frac=1.0).index[:10])
            rest = [n for n in pl.index if n not in cov and row.loc[n, sp + '_px'] > 0]
            assert len(new) == 10 and len(rest) >= 5, (sp, fl, d, len(new), len(rest))
            log.append(f'# draw {d} {sp:14s} @ {fl:17s}: {len(new)} new tiles (of {len(cand)} cover tiles with it), '
                       f'{len(rest)} tiles with it left in the rest of the flight')
            draws += [(d, fl, sp, 'new', path[n]) for n in sorted(new)]
for sp in sorted({c for c, _ in CELLS}):
    for d in (1, 2, 3):
        ex = sorted(lilly_extras.get((sp, d)) or extras(sp, d))
        assert not any(site(row.loc[n, 'site']) in sites_with[sp] for n in ex), sp   # only the base's source sites
        b = [n for n in ex if not species_in(n)]
        k = [n for n in ex if species_in(n)]
        cnt = {c: sum(c in species_in(n) for n in k) for c in SP if c != sp}
        src = 'Lilly\'s head JSONs' if (sp, d) in lilly_extras else 'replicated (no head yet)'
        log.append(f'# extras {sp:14s} draw {d}: {len(b)} background-only, {len(k)} known-species tiles {cnt} [{src}]')
        bg += [(d, sp, path[n]) for n in b]
        known += [(d, sp, ','.join(species_in(n)), path[n]) for n in k]

HEAD = ('# Task 2 tile lists (written by splits/task2/make_tile_lists.py; see splits/task2/README.md).\n'
        '# Draw d = 1, 2, 3 everywhere. Tile paths relative to the repo root, as in stats_imagewise.csv.\n')
draw_log = [l for l in log if l.startswith('# draw')]
with open(os.path.join(OUT, 'draws_k10.txt'), 'w') as f:
    f.write(HEAD + '# set=new: the 10 training tiles of the new species for that cell (draw 1 of the 8 cv3 cells = the tiles of\n'
            '#   the 26 Nov runs and Lilly\'s heads). set=cover: the whole cover draw of the flight (10 tiles per species with\n'
            '#   >= 10 tiles in the flight, seed d); score on the REST OF THE FLIGHT = every tile of the flight\n'
            '#   (train/test/val folders) minus these. R. typhina cells are at sites of other folds (see the handover).\n'
            + '\n'.join(draw_log) + '\ndraw\tflight\tspecies\tset\ttile\n')
    f.writelines('\t'.join(map(str, r)) + '\n' for r in draws)
with open(os.path.join(OUT, 'known_species_tiles.txt'), 'w') as f:
    f.write(HEAD + '# Up to 50 tiles per known species from the base\'s source sites (Lilly\'s replay draw; fewer where a\n'
            '#   species has fewer tiles there). base = the held-out (new) species; same set for every cell of that species.\n'
            + '\n'.join(l for l in log if 'extras' in l) + '\ndraw\tbase\tspecies_in_tile\ttile\n')
    f.writelines('\t'.join(map(str, r)) + '\n' for r in known)
with open(os.path.join(OUT, 'background_tiles.txt'), 'w') as f:
    f.write(HEAD + '# 200 background-only tiles from the base\'s source sites (Lilly\'s draw). base = the held-out (new) species.\n'
            'draw\tbase\ttile\n')
    f.writelines('\t'.join(map(str, r)) + '\n' for r in bg)
print('\n'.join(log)); print(len(draws), 'draw rows,', len(known), 'known rows,', len(bg), 'background rows')
