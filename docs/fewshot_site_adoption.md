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
- **Means:** a bare flight number is the mean of its 3 draws. ``0.951 (2/3)`` is the mean of the draws scored so far. **Mean of cvN** and **Mean overall** stay empty until every flight in the group has 3 draws, then they are the mean of the three per-draw means of that group, and ± is the standard deviation of those three.

## Runs

`scripts/task1_jobs.py` writes the per-run tile lists and `jobs.tsv`. `scripts/queues/queue_2026-12-06_task1.sh` trains and scores them (fine-tunes: `train.py +experiment=adapt_site_a1`; PlantCLEF: `scripts/task1_plantclef.py`). `scripts/task1_results.py` fills the three tables below from the scored `F1-avg-wo0`.

<!-- table-a1 -->
## Table A1: fine-tuning

| Fold | Flight | Received | 10 tiles | + Background | + Bg & known | Frozen encoder |
|---|---|---|---|---|---|---|
| cv1 | Arlesheim_1_1 | 0.982 | 0.948 | 0.974 | 0.980 | 0.981 |
| cv1 | Dietikon_1_2 | 0.897 | 0.084 | 0.149 | 0.880 | 0.891 |
| cv1 | Basel_3_1 | 0.363 | 0.185 | 0.190 | 0.326 | 0.350 |
| cv1 | Aarau_1_1 | 0.755 | 0.507 | 0.610 | 0.677 | 0.733 |
| cv1 | **Mean of cv1** | 0.749±0.011 | 0.431±0.075 | 0.481±0.048 | 0.716±0.037 | 0.739±0.006 |
| cv2 | Aarau_3_1 | 0.965 | 0.949 | 0.969 | 0.974 | 0.971 |
| cv2 | Olten_1_2 | 0.342 | 0.167 | 0.173 | 0.320 | 0.354 |
| cv2 | Aarau_2_2 | 0.725 | 0.067 | 0.073 | 0.715 | 0.745 |
| cv2 | Ardon_3_1 | 0.509 | 0.000 | 0.111 | 0.538 | 0.489 |
| cv2 | **Mean of cv2** | 0.635±0.004 | 0.296±0.042 | 0.331±0.068 | 0.637±0.047 | 0.640±0.006 |
| cv3 | Dornach_1_1 | 0.469 | 0.139 | 0.152 | 0.479 | 0.447 |
| cv3 | Rivera_1_1 | 0.751 | 0.347 | 0.336 | 0.727 | 0.710 |
| cv3 | Basel_2_3 | 0.584 | 0.080 | 0.103 | 0.570 | 0.575 |
| cv3 | Waltenschwil_1_1 | 0.954 | 0.752 | 0.942 | 0.922 | 0.938 |
| cv3 | **Mean of cv3** | 0.689±0.002 | 0.330±0.051 | 0.383±0.009 | 0.674±0.007 | 0.667±0.012 |
| cv4 | Sion_1_1 | 0.789 | 0.416 | 0.445 | 0.752 | 0.791 |
| cv4 | Rivera_2_2 | 0.279 | 0.087 | 0.098 | 0.263 | 0.238 |
| cv4 | Dornach_2_2 | 0.533 | 0.002 | 0.004 | 0.495 | 0.501 |
| cv4 | Ardon_1_2 | 0.194 | 0.010 | 0.028 | 0.262 | 0.211 |
| cv4 | **Mean of cv4** | 0.449±0.022 | 0.129±0.006 | 0.144±0.022 | 0.443±0.043 | 0.435±0.009 |
| cv5 | Chamoson_1_1 | 0.589 | 0.064 | 0.073 | 0.497 | 0.582 |
| cv5 | Ardon_2_1 | 0.389 | 0.057 | 0.060 | 0.445 | 0.397 |
| cv5 | Basel_4_3 | 0.395 | 0.089 | 0.141 | 0.459 | 0.422 |
| cv5 | Rueti_1_1 | 0.624 | 0.220 | 0.299 | 0.560 | 0.568 |
| cv5 | **Mean of cv5** | 0.499±0.035 | 0.108±0.025 | 0.143±0.036 | 0.490±0.025 | 0.492±0.030 |
|  | **Mean overall** | 0.604±0.007 | 0.259±0.025 | 0.296±0.034 | 0.592±0.017 | 0.595±0.011 |
<!-- /table-a1 -->

<!-- table-a2 -->
## Table A2: PlantCLEF

| Fold | Flight | Received | 10 tiles | + Background | + Bg & known |
|---|---|---|---|---|---|
| cv1 | Arlesheim_1_1 | 0.982 | 0.636 | 0.865 | 0.956 |
| cv1 | Dietikon_1_2 | 0.897 | 0.034 | 0.077 | 0.632 |
| cv1 | Basel_3_1 | 0.363 | 0.164 | 0.171 | 0.241 |
| cv1 | Aarau_1_1 | 0.755 | 0.146 | 0.155 | 0.313 |
| cv1 | **Mean of cv1** | 0.749±0.011 | 0.245±0.028 | 0.317±0.039 | 0.535±0.022 |
| cv2 | Aarau_3_1 | 0.965 | 0.814 | 0.876 | 0.920 |
| cv2 | Olten_1_2 | 0.342 | 0.110 | 0.085 | 0.323 |
| cv2 | Aarau_2_2 | 0.725 | 0.068 | 0.267 | 0.634 |
| cv2 | Ardon_3_1 | 0.509 | 0.000 | 0.000 | 0.282 |
| cv2 | **Mean of cv2** | 0.635±0.004 | 0.248±0.047 | 0.307±0.021 | 0.540±0.039 |
| cv3 | Dornach_1_1 | 0.469 | 0.041 | 0.043 | 0.354 |
| cv3 | Rivera_1_1 | 0.751 | 0.293 | 0.321 | 0.468 |
| cv3 | Basel_2_3 | 0.584 | 0.011 | 0.019 | 0.369 |
| cv3 | Waltenschwil_1_1 | 0.954 | 0.383 | 0.795 | 0.826 |
| cv3 | **Mean of cv3** | 0.689±0.002 | 0.182±0.039 | 0.295±0.027 | 0.504±0.016 |
| cv4 | Sion_1_1 | 0.789 | 0.194 | 0.394 | 0.488 |
| cv4 | Rivera_2_2 | 0.279 | 0.021 | 0.055 | 0.153 |
| cv4 | Dornach_2_2 | 0.533 | 0.001 | 0.007 | 0.313 |
| cv4 | Ardon_1_2 | 0.194 | 0.008 | 0.013 | 0.129 |
| cv4 | **Mean of cv4** | 0.449±0.022 | 0.056±0.028 | 0.118±0.014 | 0.271±0.020 |
| cv5 | Chamoson_1_1 | 0.589 | 0.026 | 0.080 | 0.451 |
| cv5 | Ardon_2_1 | 0.389 | 0.062 | 0.114 | 0.387 |
| cv5 | Basel_4_3 | 0.395 | 0.006 | 0.021 | 0.166 |
| cv5 | Rueti_1_1 | 0.624 | 0.080 | 0.186 | 0.303 |
| cv5 | **Mean of cv5** | 0.499±0.035 | 0.043±0.013 | 0.100±0.021 | 0.327±0.036 |
|  | **Mean overall** | 0.604±0.007 | 0.155±0.009 | 0.227±0.019 | 0.435±0.017 |
<!-- /table-a2 -->

<!-- table-b -->
## Table B: final comparison

One A1 variant and one A2 variant for the whole table: the variant with the highest overall mean. The headers name them once the scores are in.

| Fold | Flight | Received | Fine-tuning (Frozen encoder) | PlantCLEF (+ Bg & known) |
|---|---|---|---|---|
| cv1 | Arlesheim_1_1 | 0.982 | 0.981 | 0.956 |
| cv1 | Dietikon_1_2 | 0.897 | 0.891 | 0.632 |
| cv1 | Basel_3_1 | 0.363 | 0.350 | 0.241 |
| cv1 | Aarau_1_1 | 0.755 | 0.733 | 0.313 |
| cv1 | **Mean of cv1** | 0.749±0.011 | 0.739±0.006 | 0.535±0.022 |
| cv2 | Aarau_3_1 | 0.965 | 0.971 | 0.920 |
| cv2 | Olten_1_2 | 0.342 | 0.354 | 0.323 |
| cv2 | Aarau_2_2 | 0.725 | 0.745 | 0.634 |
| cv2 | Ardon_3_1 | 0.509 | 0.489 | 0.282 |
| cv2 | **Mean of cv2** | 0.635±0.004 | 0.640±0.006 | 0.540±0.039 |
| cv3 | Dornach_1_1 | 0.469 | 0.447 | 0.354 |
| cv3 | Rivera_1_1 | 0.751 | 0.710 | 0.468 |
| cv3 | Basel_2_3 | 0.584 | 0.575 | 0.369 |
| cv3 | Waltenschwil_1_1 | 0.954 | 0.938 | 0.826 |
| cv3 | **Mean of cv3** | 0.689±0.002 | 0.667±0.012 | 0.504±0.016 |
| cv4 | Sion_1_1 | 0.789 | 0.791 | 0.488 |
| cv4 | Rivera_2_2 | 0.279 | 0.238 | 0.153 |
| cv4 | Dornach_2_2 | 0.533 | 0.501 | 0.313 |
| cv4 | Ardon_1_2 | 0.194 | 0.211 | 0.129 |
| cv4 | **Mean of cv4** | 0.449±0.022 | 0.435±0.009 | 0.271±0.020 |
| cv5 | Chamoson_1_1 | 0.589 | 0.582 | 0.451 |
| cv5 | Ardon_2_1 | 0.389 | 0.397 | 0.387 |
| cv5 | Basel_4_3 | 0.395 | 0.422 | 0.166 |
| cv5 | Rueti_1_1 | 0.624 | 0.568 | 0.303 |
| cv5 | **Mean of cv5** | 0.499±0.035 | 0.492±0.030 | 0.327±0.036 |
|  | **Mean overall** | 0.604±0.007 | 0.595±0.011 | 0.435±0.017 |
<!-- /table-b -->
