# PlantCLEF 2024 encoder and few-shot experiments: what is on main

These files hold the results of the PlantCLEF 2024 / DINOv2 ViT experiments and of the few-shot
species adaption with a frozen PlantCLEF encoder + linear head:

| Path | Content |
|---|---|
| `docs/plantclef2024_vit_notes_en.md`, `docs/plantclef2024_vit_results/` | ViT encoders in the U-Net (PlantCLEF vs DINOv2 vs MiT-b2), full labels |
| `docs/plantclef2024_fewshot_en.md` | few-shot new species, leave-one-species-out (k = 1, 3, 10, 30; random vs single-flight draws) |
| `docs/plantclef2024_fewshot_adapt_en.md` | species adaption on the teammates' split (2026-12-03) |
| `docs/plantclef2024_fewshot_results/` | result tables of the above, task 2 table A2 (`task2_a2_pc24_*`), C. stoebe at Volketswil (`flockenblume_volketswil_*`) |
| `splits/flockenblume/` | tile lists of the C. stoebe test |
| `fig_scripts/` | scripts that draw the result and method figures (see its README) |
| `fewshot_probe.py`, `scripts/task2_a2_plantclef.py`, `scripts/flockenblume_adapt.py`, `scripts/plot_*.py`, `scripts/analyze_fewshot.py`, `scripts/extract_pc24_backbone.py`, `scripts/queues/queue_2026-1*-*` | the code and queues that produced the results |

**The training code changes are not on main.** The scripts above were run on branch `plantclef2024`, whose
`train.py`, `models/`, `datasets/` and `configs/` add options that main does not have: ViT encoder weights,
layer-wise LR decay and LP-FT (`encoder_weights_path`, `layer_decay`, `freeze_encoder_epochs`), few-shot draws
with a seed, per species and from one flight (`few_shot_seed`, `few_shot_k` / `few_shot_mode` as
`{species: value}`, `random_flight`), `reset_head_classes` and `test_ckpt`. Main implemented some of these in its
own way (`init_new_class`, `few_shot_mode: exact`, `skip_test`), so the two were not merged. To rerun the
experiments, check out `plantclef2024`. The figure scripts that read only committed files
(`make_task2_*`, `make_final_flow_ppt.py`, `make_plantclef_explainer_tokens_ppt.py`) run on main.
