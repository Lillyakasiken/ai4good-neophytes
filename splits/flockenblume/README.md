# Flockenblume (*Centaurea stoebe*) at Volketswil: a species no model has seen

The six species of task 2 were held out on purpose, and the received model knows all of them. *Centaurea stoebe* is in no training set and grows at one site, `../data/NeophytesVolketswil`. This is the case task 2 was defined for, run with the task 2 protocol (`splits/task2/README.md`).

Code: `scripts/flockenblume_adapt.py`, queue `scripts/queues/queue_2026-12-10_flockenblume.sh` (branch `plantclef2024`).

## What differs from task 2

| | Task 2 (final tables) | Flockenblume |
|---|---|---|
| New species | one of the six, held out | *C. stoebe*, class 7 (new) |
| Classes | 7 | 8 |
| Fine-tuning starts from | a five-species base | the cv3 received model, with an 8th output row = mean of the six species rows |
| PlantCLEF head | 7 outputs, from scratch | 8 outputs, from scratch |
| Extra tiles from | the base's source sites | the cv3 training sites (the sites of the received model) |
| Ceiling | the received model | none exists. Reference instead: all labelled tiles of the flight's `train` folder, scored on its `test` and `val` folders |
| Received model on the species | 0.68 F1 | 0 by construction (k = 0); scored to see what it predicts there |

The fine-tuning arm is a re-implementation of the A1 recipe (`configs/experiment/adapt_novel_a1.yaml` on `main`) inside `flockenblume_adapt.py`: AdamW, encoder 5e-5, decoder and head 5e-4, cosine to 1e-6, focal loss, bf16, final weights. It is not Max's training code.

## Files (written by `python scripts/flockenblume_adapt.py prepare`)

Same format as `splits/task2/`. Tab-separated, `#` lines are comments, tile paths relative to the repo root.

| File | Rows |
|---|---|
| `draws_k10.txt` | `draw flight species set tile`. `set=new`: the 10 training tiles. `set=cover`: the tiles left out of scoring (here the same 10). |
| `background_tiles.txt` | `draw base tile`: 200 background-only tiles of the cv3 training sites |
| `known_species_tiles.txt` | `draw base species_in_tile tile`: up to 50 tiles per known species of the cv3 training sites |
| `dataset.json` | pixel value of the species in the masks, the value mapping, the flights found |

**Draws** d = 1, 2, 3:
- **The 10 tiles:** `RandomState(d)` over the tiles of the flight that contain the species, in dataset order (folders train, test, val; sorted names).
- **The extra tiles:** `RandomState(d)`, 50 per known species in class order, then 200 background-only (the rule of `fewshot_probe.py adapt_selection`).

`prepare` keeps existing lists: it stops if a rerun would change a tile.

## Training sets and scoring

| Variant | Tiles |
|---|---|
| 10 tiles (`tiles`) | `draws_k10.txt` rows `d, new` |
| + Background (`bg`) | + `background_tiles.txt` rows `d` |
| + Bg & known (`bgknown`) | + `known_species_tiles.txt` rows `d` |
| Frozen encoder (`frz`, fine-tuning only) | as `bgknown`, encoder frozen |
| Reference (`full`) | every tile of the flight's `train` folder + the `bgknown` set |

**Same in every variant:** all labels kept (8 classes), batch 8, 512 crops, the `inverse_image` sampler, steps = 30 × ⌈n_bgknown / 8⌉ (`full`: 30 passes over its own set), training seed = d.

**Scoring:** every tile of the flight (train, test and val folders) minus the 10 training tiles of the draw; F1 / P / R of *C. stoebe* from the confusion matrix. The reference is read on the test and val folders only, and so is the 10-tile model it is compared with.

Results: `results/flockenblume/k10/table.md`, `cells.csv`, one JSON per model.
