# Figure scripts

Scripts that draw the result and method figures of the report, moved here from `../slides_figures` (2026-12-16).
They were written for the talk slides (16.54 × 15.9 cm or 32.5 × 14 cm at 300 dpi).

Data figures (numbers read from result files; no GPU, no data files):

| Script | Figures | Reads |
|---|---|---|
| `make_fewshot_figs_ppt.py` | few-shot new species (leave-one-species-out): setup, result per species, features and k curve, random vs single-flight draws, token size | `results/fewshot/{loso,cv3_bdavidii}`, `results/cv/512_dev_*`, via `scripts/plot_fewshot.py` |
| `make_task2_results_ppt.py` | task 2: per species vs the received model; ablation of the training set | `docs/plantclef2024_fewshot_results/task2_a2_pc24_cells_2026-12-07.csv` |
| `make_task2_overprediction_ppt.py` | task 2: predicted / true area of the new species per training set | same CSV |
| `make_plantclef_figs_ppt.py` | MiT-b2 vs PlantCLEF vs DINOv2 encoders: full-label results, frozen features | `lightning_logs/`, `wandb/`, via `scripts/plot_vit_512.py` |
| `make_result_figs_ppt.py` | baseline: validation vs test, failure modes, crop size and seeds | `lightning_logs/` (run dirs listed in `RUNS`) |
| `make_flockenblume_results_ppt.py` | C. stoebe at Volketswil: ablation; comparison with the six task 2 species | `results/flockenblume/k10/cells.csv` (committed copy: `docs/plantclef2024_fewshot_results/flockenblume_volketswil_cells_2026-12-10.csv`), task 2 CSV |

Method figures (text and numbers written in the script):

| Script | Figures |
|---|---|
| `make_plantclef_explainer_tokens_ppt.py` | PlantCLEF encoder + linear head (`both` / `both lean`: method summary) |
| `make_final_flow_ppt.py` | flow of the task 1 and task 2 protocols |

Run from the repo root:

    python fig_scripts/<script> <repo root> <output dir>   # data figures
    python fig_scripts/<script> <output dir>               # method figures
