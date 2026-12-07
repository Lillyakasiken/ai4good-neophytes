# Task 2 (species adaption): tile lists of the final tables

A new invasive species is labelled on 10 tiles of one flight, at a site the model has never seen. Two architectures learn it from the same tiles:
- **fine-tuning:** Alexandru's five-species base, MiT-b2 U-Net, `configs/experiment/adapt_novel_a1.yaml`;
- **PlantCLEF:** a frozen PlantCLEF ViT + linear head (`fewshot_probe.py adapt`, branch `plantclef2024`).

Every run of either architecture takes its tiles from these lists. Don't draw new tiles.

## Split (Alexandru's novel-species split)

- **Base per species:** trained on the cv3 training sites without every site where the species grows (branch `explorer`, `data.novel.stage=base`). The checkpoints are listed in `adapt_novel_a1.yaml` (`novel_bases`). `data.novel_species` picks the base.
- **The 10 tiles:** from one flight at a site where the species grows, so the base never saw that site.
- **Extra tiles:** background and known species, only from the base's source sites. `make_tile_lists.py` asserts both.

## Cells (12)

The scored rest of the flight keeps ≥ 5 tiles with the species in every draw.

| Species | Flights | Received ceiling |
|---|---|---|
| *B. davidii* | Basel_2_3, Rivera_1_1, Dornach_1_1 | cv3 |
| *S. inaequidens* | Basel_2_3 | cv3 |
| *A. altissima* | Basel_2_3, Dornach_1_1 | cv3 |
| *R. japonica* | Waltenschwil_1_1 | cv3 |
| *B. orientalis* | Dornach_1_1 | cv3 |
| *R. typhina* | Aarau_1_1, Aarau_2_2, Sion_1_1, Rueti_1_1 | cv1, cv2, cv4, cv5 |

*R. typhina* grows at no cv3 test site with ≥ 10 tiles. Its received ceiling is therefore the model of the course fold that holds its site out, because the cv3 received model trained on these sites.

## Files

Tab-separated. Lines starting with `#` are comments, including counts per cell. Tile paths are relative to the repo root.

| File | Rows |
|---|---|
| `draws_k10.txt` | `draw flight species set tile`. `set=new`: the 10 training tiles of the species for that cell and draw. `set=cover`: the whole draw of the flight (10 tiles per species), left out of scoring. |
| `background_tiles.txt` | `draw base tile`: 200 background-only tiles of the base's source sites |
| `known_species_tiles.txt` | `draw base species_in_tile tile`: up to 50 tiles per known species of the base's source sites |

`base` = the held-out (new) species. A base uses the same extra tiles in every one of its cells.

**Draws** d = 1, 2, 3:
- **The 10 tiles:** a joint draw of the flight with numpy seed d (rarest species first). Seed 1 reproduces the draw of the first adaption runs. Draw 1 of the 8 cv3 cells keeps the tiles of those runs.
- **The extra tiles:** `RandomState(d)` as in `fewshot_probe.py adapt_selection`. They are taken from her head JSONs where they exist; for *R. typhina* the same rule is replicated, and the replication gives back all 15 of her existing sets.

Regenerate on the node from the repo root with `python splits/task2/make_tile_lists.py`. It reproduces the files exactly.

## Training sets (cell = species `sp` at flight `fl`, draw `d`)

| Variant (A1 / A2 table) | Tiles |
|---|---|
| 10 tiles (`k10`) | `draws_k10.txt` rows `d, fl, sp, new` |
| + Background (`bg`) | + `background_tiles.txt` rows `d, sp` |
| + Bg & known (`bgknown`) | + `known_species_tiles.txt` rows `d, sp` |
| Frozen encoder (`frz`, fine-tuning only) | as `bgknown`, encoder frozen |

**Same in every variant:**
- all labels kept (7 classes);
- steps = 30 × ⌈n_bgknown / 8⌉ at batch 8 (1,530–1,740);
- training seed = d.

**Scoring:**
- **Scored tiles:** the rest of the flight, i.e. every tile of `fl` (train, test and val folders) minus that draw's `set=cover` tiles.
- **Metric:** F1 / P / R of the new species, from the flight's confusion matrix.
- **Received:** scored on the same tiles.

The fine-tuning runs: `scripts/task2_a1_jobs.py` (job list) and `scripts/queues/queue_2026-12-06_task2_a1.sh`.
