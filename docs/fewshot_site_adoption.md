## The question

The model already knows all six species. It is fine-tuned on 10 tiles of one new flight at a held-out site. How much do those 10 tiles change the score on the rest of the flight, and does a frozen PlantCLEF head do better on the same tiles?

- **Fine-tuning (A1):** the received MiT-b2 U-Net of the course fold that holds the site out, fine-tuned on the tile set. No new output row.
- **PlantCLEF (A2):** a frozen PlantCLEF ViT-B/14 with a BatchNorm + 1×1 head to the same 7 classes, trained on the same tile set and the same number of steps.

The received model of the fold is the only baseline. The species protocol, with its five-species bases, stays in [`splits/task2/README.md`](../splits/task2/README.md).

## Cells

One flight per held-out site, five folds × four sites, draws d = 1, 2, 3. cv3 keeps the flights already used. Elsewhere the flight is the one task 2 uses when the site appears there, otherwise the flight with the most species that have at least 10 tiles.

| Fold | Flights | Received model (seed 42) |
|---|---|---|
| cv1 | Arlesheim_1_1, Dietikon_1_2, Basel_3_1, Aarau_1_1 | `20261013_180723.671148_np_cv1_Unet_mit_b2_512_s42` |
| cv2 | Aarau_3_1, Olten_1_2, Aarau_2_2, Ardon_3_1 | `20261125_184139.184541_np_cv2_Unet_mit_b2_512_s42` |
| cv3 | Dornach_1_1, Rivera_1_1, Basel_2_3, Waltenschwil_1_1 | `20261013_002801.261406_np_cv3_Unet_mit_b2_512_s42` |
| cv4 | Sion_1_1, Rivera_2_2, Dornach_2_2, Ardon_1_2 | `20261126_035444.196176_np_cv4_Unet_mit_b2_512_s42` |
| cv5 | Chamoson_1_1, Ardon_2_1, Basel_4_3, Rueti_1_1 | `20261126_125625.295202_np_cv5_Unet_mit_b2_512_s42` |

## Tile files

[`splits/task1/`](../splits/task1/README.md), written by `splits/task1/make_tile_lists.py`.

| File | Content | Columns |
|---|---|---|
| `draws_k10.txt` | 10 tiles of the flight (`set=cover`) and 10 background-only tiles of that same flight (`set=bg`) | `draw fold flight set tile` |
| `background_tiles.txt` | 200 background-only tiles from the fold's training sites | `draw fold tile` |
| `known_species_tiles.txt` | Up to 50 tiles per species from the fold's training sites | `draw fold species_in_tile tile` |

- **10 tiles (`k10`):** `set=cover`, 10 tiles in total. Numpy seed = draw. The rarest species with at least 10 tiles in the flight is drawn first, and the draw stops at 10. A later species is included only when it shares one of those tiles. Every label on a mixed tile stays.
- **+ Background (`bg`):** the cover tiles plus the 10 `set=bg` tiles. `RandomState(draw)`. Those 10 are not part of the cover draw.
- **+ Bg & known (`bgknown`):** the cover tiles plus the 200 background tiles and the known-species tiles. `RandomState(draw)`. This variant does not add the 10 local background tiles.
- **Frozen encoder (`frz`, fine-tuning only):** the bg-and-known list, encoder frozen.

**Steps:** `30 × ceil(n_bgknown / 8)` at batch 8, shared by every variant of a cell and draw. Training seed = draw.

## Scoring

- **Scored tiles:** every tile of the flight (train, test, val) minus that draw's cover tiles and minus its 10 local background tiles. The same tiles are scored for the received model, every fine-tune, and every PlantCLEF head, including the runs that never train on those 10.
- **Metric:** `F1-avg-wo0` (mean species F1, background excluded). A species with no labelled pixels on the scored tiles drops out.
- **Means:** each flight is the mean of its 3 draws. **Mean of cvN** and **Mean overall** are the mean of the flights in that group, and ± is the standard deviation of the three per-draw means of that group.

## Runs

`scripts/task1_jobs.py` writes the per-run tile lists and `jobs.tsv`. `scripts/queues/queue_2026-12-06_task1.sh` trains and scores them (fine-tunes: `train.py +experiment=adapt_site_a1`; PlantCLEF: `scripts/task1_plantclef.py`). `scripts/task1_results.py` fills the three tables below from the scored `F1-avg-wo0`. The queue is not started.

<!-- table-a1 -->
## Table A1: fine-tuning

| Fold | Flight | Received | 10 tiles | + Background | + Bg & known | Frozen encoder |
|---|---|---|---|---|---|---|
| cv1 | Arlesheim_1_1 | 0.982 | – | – | – | – |
| cv1 | Dietikon_1_2 | 0.897 | – | – | – | – |
| cv1 | Basel_3_1 | 0.363 | – | – | – | – |
| cv1 | Aarau_1_1 | 0.755 | – | – | – | – |
| cv1 | **Mean of cv1** | 0.749±0.011 | –±– | –±– | –±– | –±– |
| cv2 | Aarau_3_1 | 0.965 | – | – | – | – |
| cv2 | Olten_1_2 | 0.342 | – | – | – | – |
| cv2 | Aarau_2_2 | 0.725 | – | – | – | – |
| cv2 | Ardon_3_1 | 0.509 | – | – | – | – |
| cv2 | **Mean of cv2** | 0.635±0.004 | –±– | –±– | –±– | –±– |
| cv3 | Dornach_1_1 | 0.469 | – | – | – | – |
| cv3 | Rivera_1_1 | 0.751 | – | – | – | – |
| cv3 | Basel_2_3 | 0.584 | – | – | – | – |
| cv3 | Waltenschwil_1_1 | 0.954 | – | – | – | – |
| cv3 | **Mean of cv3** | 0.689±0.002 | –±– | –±– | –±– | –±– |
| cv4 | Sion_1_1 | 0.789 | – | – | – | – |
| cv4 | Rivera_2_2 | 0.279 | – | – | – | – |
| cv4 | Dornach_2_2 | 0.533 | – | – | – | – |
| cv4 | Ardon_1_2 | 0.194 | – | – | – | – |
| cv4 | **Mean of cv4** | 0.449±0.022 | –±– | –±– | –±– | –±– |
| cv5 | Chamoson_1_1 | 0.589 | – | – | – | – |
| cv5 | Ardon_2_1 | 0.389 | – | – | – | – |
| cv5 | Basel_4_3 | 0.395 | – | – | – | – |
| cv5 | Rueti_1_1 | 0.624 | – | – | – | – |
| cv5 | **Mean of cv5** | 0.499±0.035 | –±– | –±– | –±– | –±– |
|  | **Mean overall** | 0.604±0.007 | –±– | –±– | –±– | –±– |
<!-- /table-a1 -->

<!-- table-a2 -->
## Table A2: PlantCLEF

| Fold | Flight | Received | 10 tiles | + Background | + Bg & known |
|---|---|---|---|---|---|
| cv1 | Arlesheim_1_1 | 0.982 | – | – | – |
| cv1 | Dietikon_1_2 | 0.897 | – | – | – |
| cv1 | Basel_3_1 | 0.363 | – | – | – |
| cv1 | Aarau_1_1 | 0.755 | – | – | – |
| cv1 | **Mean of cv1** | 0.749±0.011 | –±– | –±– | –±– |
| cv2 | Aarau_3_1 | 0.965 | – | – | – |
| cv2 | Olten_1_2 | 0.342 | – | – | – |
| cv2 | Aarau_2_2 | 0.725 | – | – | – |
| cv2 | Ardon_3_1 | 0.509 | – | – | – |
| cv2 | **Mean of cv2** | 0.635±0.004 | –±– | –±– | –±– |
| cv3 | Dornach_1_1 | 0.469 | – | – | – |
| cv3 | Rivera_1_1 | 0.751 | – | – | – |
| cv3 | Basel_2_3 | 0.584 | – | – | – |
| cv3 | Waltenschwil_1_1 | 0.954 | – | – | – |
| cv3 | **Mean of cv3** | 0.689±0.002 | –±– | –±– | –±– |
| cv4 | Sion_1_1 | 0.789 | – | – | – |
| cv4 | Rivera_2_2 | 0.279 | – | – | – |
| cv4 | Dornach_2_2 | 0.533 | – | – | – |
| cv4 | Ardon_1_2 | 0.194 | – | – | – |
| cv4 | **Mean of cv4** | 0.449±0.022 | –±– | –±– | –±– |
| cv5 | Chamoson_1_1 | 0.589 | – | – | – |
| cv5 | Ardon_2_1 | 0.389 | – | – | – |
| cv5 | Basel_4_3 | 0.395 | – | – | – |
| cv5 | Rueti_1_1 | 0.624 | – | – | – |
| cv5 | **Mean of cv5** | 0.499±0.035 | –±– | –±– | –±– |
|  | **Mean overall** | 0.604±0.007 | –±– | –±– | –±– |
<!-- /table-a2 -->

<!-- table-b -->
## Table B: final comparison

One A1 variant and one A2 variant for the whole table: the variant with the highest overall mean. The headers name them once the scores are in.

| Fold | Flight | Received | Fine-tuning (A1) | PlantCLEF (A2) |
|---|---|---|---|---|
| cv1 | Arlesheim_1_1 | 0.982 | – | – |
| cv1 | Dietikon_1_2 | 0.897 | – | – |
| cv1 | Basel_3_1 | 0.363 | – | – |
| cv1 | Aarau_1_1 | 0.755 | – | – |
| cv1 | **Mean of cv1** | 0.749±0.011 | –±– | –±– |
| cv2 | Aarau_3_1 | 0.965 | – | – |
| cv2 | Olten_1_2 | 0.342 | – | – |
| cv2 | Aarau_2_2 | 0.725 | – | – |
| cv2 | Ardon_3_1 | 0.509 | – | – |
| cv2 | **Mean of cv2** | 0.635±0.004 | –±– | –±– |
| cv3 | Dornach_1_1 | 0.469 | – | – |
| cv3 | Rivera_1_1 | 0.751 | – | – |
| cv3 | Basel_2_3 | 0.584 | – | – |
| cv3 | Waltenschwil_1_1 | 0.954 | – | – |
| cv3 | **Mean of cv3** | 0.689±0.002 | –±– | –±– |
| cv4 | Sion_1_1 | 0.789 | – | – |
| cv4 | Rivera_2_2 | 0.279 | – | – |
| cv4 | Dornach_2_2 | 0.533 | – | – |
| cv4 | Ardon_1_2 | 0.194 | – | – |
| cv4 | **Mean of cv4** | 0.449±0.022 | –±– | –±– |
| cv5 | Chamoson_1_1 | 0.589 | – | – |
| cv5 | Ardon_2_1 | 0.389 | – | – |
| cv5 | Basel_4_3 | 0.395 | – | – |
| cv5 | Rueti_1_1 | 0.624 | – | – |
| cv5 | **Mean of cv5** | 0.499±0.035 | –±– | –±– |
|  | **Mean overall** | 0.604±0.007 | –±– | –±– |
<!-- /table-b -->
