# Task 1 (site adaption): tile lists of the final tables

The model already knows all six species. One flight at a held-out site is the new site. Two architectures train on the same tiles of that flight:

- **fine-tuning:** the received MiT-b2 U-Net of the course fold, `configs/experiment/adapt_site_a1.yaml`;
- **PlantCLEF:** a frozen PlantCLEF ViT-B/14 and a BatchNorm + 1×1 head to 7 classes, `scripts/task1_plantclef.py`.

The received model is the only baseline. The species protocol stays in `splits/task2/README.md`.

## Cells (20)

One flight per held-out site. cv3 keeps the flights already used.

| Fold | Flights |
|---|---|
| cv1 | Arlesheim_1_1, Dietikon_1_2, Basel_3_1, Aarau_1_1 |
| cv2 | Aarau_3_1, Olten_1_2, Aarau_2_2, Ardon_3_1 |
| cv3 | Dornach_1_1, Rivera_1_1, Basel_2_3, Waltenschwil_1_1 |
| cv4 | Sion_1_1, Rivera_2_2, Dornach_2_2, Ardon_1_2 |
| cv5 | Chamoson_1_1, Ardon_2_1, Basel_4_3, Rueti_1_1 |

## Files

Tab-separated. Lines starting with `#` are comments. Tile paths are relative to the repo root. Regenerate from the repo root with `python splits/task1/make_tile_lists.py`.

| File | Rows |
|---|---|
| `draws_k10.txt` | `draw fold flight set tile`. `set=cover`: the k10 training set. `set=bg`: 10 background-only tiles of the same flight. |
| `background_tiles.txt` | `draw fold tile`: 200 background-only tiles of the fold's training sites |
| `known_species_tiles.txt` | `draw fold species_in_tile tile`: up to 50 tiles per species of the fold's training sites |

The extras of a fold are the same for every one of its flights. Draws d = 1, 2, 3. The 10 tiles use numpy seed d: the rarest species with at least 10 tiles in the flight fills them, and the draw stops at 10. The 10 local background tiles and the extras use `RandomState(d)`.

## Training sets (cell = flight `fl` of fold `fold`, draw `d`)

| Variant | Tiles |
|---|---|
| 10 tiles (`k10`) | `set=cover` |
| + Background (`bg`) | cover + `set=bg` |
| + Bg & known (`bgknown`) | cover + the fold's 200 background tiles + its known-species tiles. The 10 local background tiles are not in this set. |
| Frozen encoder (`frz`, fine-tuning only) | as `bgknown`, encoder frozen |

**Same in every variant:** all labels kept (7 classes); steps = 30 × ⌈n_bgknown / 8⌉ at batch 8; training seed = d.

**Scoring:** every tile of the flight (train, test, val) minus that draw's cover tiles and minus its 10 local background tiles. Metric: `F1-avg-wo0`. The received model, every fine-tune, and every PlantCLEF head use that same set.

The runs: `scripts/task1_jobs.py` and `scripts/queues/queue_2026-12-06_task1.sh`. The tables: `docs/fewshot_site_adoption.md`, filled by `scripts/task1_results.py`.
