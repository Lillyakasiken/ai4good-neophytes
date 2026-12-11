"""Fill the three tables in docs/fewshot_site_adoption.md from the scored F1-avg-wo0.

Reads lightning_logs/queue_2026-12-06_task1/map.txt (job, run directory, metrics json
relative to that run). A missing line is looked up from the run name the queue uses.
A flight cell is the mean of its 3 draws, written as a bare number. Fewer draws are
written as ``0.951 (2/3)``. Mean of cvN and Mean overall are written once every flight
of the group has all three draws: the mean of the three per-draw means, ± their
standard deviation. Table B takes the single A1 variant and the single A2 variant with
the highest overall mean.

The average is recomputed from the per-class F1: a species whose recall is missing has
no labelled pixels and drops out. test.py stores that F1 as NaN, and class_scores does
too. PlantCLEF files written before that change store 0 instead, with the recall
missing, so the table drops them on the recall rather than reading the saved average.

    python scripts/task1_results.py
"""
import argparse
import glob
import json
import os

import numpy as np

DOC = 'docs/fewshot_site_adoption.md'
QUEUE = 'lightning_logs/queue_2026-12-06_task1'
CELLS = [('cv1', 'Arlesheim_1_1'), ('cv1', 'Dietikon_1_2'), ('cv1', 'Basel_3_1'), ('cv1', 'Aarau_1_1'),
         ('cv2', 'Aarau_3_1'), ('cv2', 'Olten_1_2'), ('cv2', 'Aarau_2_2'), ('cv2', 'Ardon_3_1'),
         ('cv3', 'Dornach_1_1'), ('cv3', 'Rivera_1_1'), ('cv3', 'Basel_2_3'), ('cv3', 'Waltenschwil_1_1'),
         ('cv4', 'Sion_1_1'), ('cv4', 'Rivera_2_2'), ('cv4', 'Dornach_2_2'), ('cv4', 'Ardon_1_2'),
         ('cv5', 'Chamoson_1_1'), ('cv5', 'Ardon_2_1'), ('cv5', 'Basel_4_3'), ('cv5', 'Rueti_1_1')]
RECEIVED = {'cv1': '20261013_180723.671148_np_cv1_Unet_mit_b2_512_s42',
            'cv2': '20261125_184139.184541_np_cv2_Unet_mit_b2_512_s42',
            'cv3': '20261013_002801.261406_np_cv3_Unet_mit_b2_512_s42',
            'cv4': '20261126_035444.196176_np_cv4_Unet_mit_b2_512_s42',
            'cv5': '20261126_125625.295202_np_cv5_Unet_mit_b2_512_s42'}
A1 = ['k10', 'bg', 'bgknown', 'frz']
A2 = ['k10', 'bg', 'bgknown']
LABEL = {'k10': '10 tiles', 'bg': '+ Background', 'bgknown': '+ Bg & known', 'frz': 'Frozen encoder'}
DRAWS = (1, 2, 3)


def f1_of(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        data = json.load(f)
    if 'F1-avg-wo0' not in data and 'semseg' in data:
        data = data['semseg']
    # # per-class arrays are the authority. An empty species set stays missing
    # # rather than falling back to a PlantCLEF average that counted those species as 0.
    if has_per_class(data):
        return species_f1(data)
    value = data.get('F1-avg-wo0')
    if value is None or (isinstance(value, float) and math_isnan(value)):
        return None
    return float(value)


def has_per_class(data):
    f1, recall = data.get('F1'), data.get('Recall')
    return isinstance(f1, list) and isinstance(recall, list) and len(f1) == len(recall) and len(f1) >= 2


def species_f1(data):
    """Mean F1 of the species that have labelled pixels. Background is class 0.

    Recall is missing exactly when a species has no labelled pixels. Leaving those
    entries out matches test.py, and it leaves a stored U-Net average unchanged
    because that file already has NaN there. None when every species is missing.
    """
    if not has_per_class(data):
        return None
    f1, recall = data['F1'], data['Recall']
    kept = [float(f1[i]) for i in range(1, len(f1))
            if not math_isnan(recall[i]) and not math_isnan(f1[i])]
    if not kept:
        return None
    return float(np.mean(kept))


def math_isnan(value):
    if value is None:
        return True
    return value != value


def newest(pattern):
    found = sorted(glob.glob(pattern), key=os.path.getmtime)
    return found[-1] if found else None


def load_map(queue):
    path = os.path.join(queue, 'map.txt')
    mapped = {}
    if os.path.isfile(path):
        for line in open(path):
            job, run, rel = line.split()
            mapped[job] = os.path.join('lightning_logs', run, rel)
    return mapped


def collect(queue):
    """(kind, flight, variant, draw) -> F1-avg-wo0. kind is received, ft or pc."""
    mapped = load_map(queue)
    scores = {}
    for fold, fl in CELLS:
        for d in DRAWS:
            job = f'received_{fl}_d{d}'
            path = mapped.get(job) or newest(
                f'lightning_logs/{RECEIVED[fold]}/test_*_np_rest_d{d}_*/quantitative/metrics_semseg.json')
            value = f1_of(path) if path else None
            if value is not None:
                scores[('received', fl, '-', d)] = value
            for kind, variants in (('ft', A1), ('pc', A2)):
                for v in variants:
                    if kind == 'ft':
                        job = f'rest_a1_{fl}_d{d}_{v}'
                        path = mapped.get(job) or newest(
                            f'lightning_logs/*_np_{fold}_adapt_{fl}_a1{v}_d{d}_*_s{d}'
                            f'/test_*_np_rest_*/quantitative/metrics_semseg.json')
                    else:
                        job = f'pc_{fl}_d{d}_{v}'
                        path = mapped.get(job) or (
                            f'lightning_logs/pc_np_{fold}_adapt_{fl}_a1{v}_d{d}/quantitative/metrics_semseg.json')
                    value = f1_of(path) if path else None
                    if value is not None:
                        scores[(kind, fl, v, d)] = value
    return scores


def flight_mean(scores, kind, fl, variant):
    """(mean, n_draws). n_draws is how many of the three draws have a score."""
    vals = [scores[(kind, fl, variant, d)] for d in DRAWS if (kind, fl, variant, d) in scores]
    if not vals:
        return None, 0
    return float(np.mean(vals)), len(vals)


def group_stat(scores, kind, flights, variant):
    """Mean ± std of the per-draw means, once every flight has all three draws."""
    per_draw = []
    for d in DRAWS:
        vals = [scores.get((kind, fl, variant, d)) for fl in flights]
        if any(v is None for v in vals):
            return None
        per_draw.append(float(np.mean(vals)))
    return float(np.mean(per_draw)), float(np.std(per_draw, ddof=1))


def fmt_flight(value, n_draws):
    if value is None:
        return '–'
    text = f'{value:.3f}'
    if n_draws < len(DRAWS):
        text += f' ({n_draws}/{len(DRAWS)})'
    return text


def fmt_mean(stat):
    if stat is None:
        return '–±–'
    mean, std = stat
    return f'{mean:.3f}±{std:.3f}'


def table(headers, rows):
    out = ['| ' + ' | '.join(headers) + ' |',
           '|' + '|'.join('---' for _ in headers) + '|']
    out += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows]
    return '\n'.join(out)


def rows_for(scores, columns):
    """columns: list of (header, kind, variant). kind 'received' uses variant '-'."""
    folds = list(dict.fromkeys(f for f, _ in CELLS))
    out = []
    overall_flights = [fl for _, fl in CELLS]
    for fold in folds:
        flights = [fl for fd, fl in CELLS if fd == fold]
        for fl in flights:
            cells = [fold, fl]
            for _, kind, variant in columns:
                key_variant = '-' if kind == 'received' else variant
                cells.append(fmt_flight(*flight_mean(scores, kind, fl, key_variant)))
            out.append(cells)
        mean = [fold, '**Mean of ' + fold + '**']
        for _, kind, variant in columns:
            key_variant = '-' if kind == 'received' else variant
            mean.append(fmt_mean(group_stat(scores, kind, flights, key_variant)))
        out.append(mean)
    overall = ['', '**Mean overall**']
    for _, kind, variant in columns:
        key_variant = '-' if kind == 'received' else variant
        overall.append(fmt_mean(group_stat(scores, kind, overall_flights, key_variant)))
    out.append(overall)
    return out


def best_variant(scores, kind, variants):
    flights = [fl for _, fl in CELLS]
    ranked = []
    for v in variants:
        stat = group_stat(scores, kind, flights, v)
        if stat is not None:
            ranked.append((stat[0], v))
    if len(ranked) < len(variants):
        return None
    # # a tie keeps the earlier column (k10, then bg, then bgknown, then frz)
    return max(ranked, key=lambda item: (item[0], -variants.index(item[1])))[1]


def block(title, headers, rows):
    return title + '\n\n' + table(headers, rows) + '\n'


def replace(text, name, body):
    start, end = f'<!-- {name} -->', f'<!-- /{name} -->'
    i, j = text.index(start), text.index(end)
    return text[:i + len(start)] + '\n' + body + text[j:]


def main():
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    ap = argparse.ArgumentParser()
    ap.add_argument('--doc', default=DOC)
    ap.add_argument('--queue', default=QUEUE)
    args = ap.parse_args()
    scores = collect(args.queue)
    a1_cols = [('Received', 'received', '-')] + [(LABEL[v], 'ft', v) for v in A1]
    a2_cols = [('Received', 'received', '-')] + [(LABEL[v], 'pc', v) for v in A2]
    a1_best, a2_best = best_variant(scores, 'ft', A1), best_variant(scores, 'pc', A2)
    b_cols = [('Received', 'received', '-'),
              (f'Fine-tuning ({LABEL[a1_best]})' if a1_best else 'Fine-tuning (A1)', 'ft', a1_best or 'k10'),
              (f'PlantCLEF ({LABEL[a2_best]})' if a2_best else 'PlantCLEF (A2)', 'pc', a2_best or 'k10')]
    # # without a winner the variant columns stay empty: point them at a variant that has no scores
    if a1_best is None:
        b_cols[1] = (b_cols[1][0], 'ft', '-')
    if a2_best is None:
        b_cols[2] = (b_cols[2][0], 'pc', '-')
    headers = ['Fold', 'Flight']
    text = open(args.doc).read()
    text = replace(text, 'table-a1', block(
        '## Table A1: fine-tuning', headers + [c[0] for c in a1_cols], rows_for(scores, a1_cols)))
    text = replace(text, 'table-a2', block(
        '## Table A2: PlantCLEF', headers + [c[0] for c in a2_cols], rows_for(scores, a2_cols)))
    note = ('One A1 variant and one A2 variant for the whole table: the variant with the '
            'highest overall mean. The headers name them once the scores are in.')
    text = replace(text, 'table-b', block(
        '## Table B: final comparison\n\n' + note.rstrip('\n'), headers + [c[0] for c in b_cols],
        rows_for(scores, b_cols)))
    open(args.doc, 'w').write(text)
    n = len(scores)
    print(f'{n} scores written into {args.doc}'
          + (f'; B uses fine-tuning {LABEL[a1_best]}, PlantCLEF {LABEL[a2_best]}' if a1_best and a2_best else ''))


if __name__ == '__main__':
    main()
