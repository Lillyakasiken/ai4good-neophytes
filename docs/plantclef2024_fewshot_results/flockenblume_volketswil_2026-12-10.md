# Flockenblume (C. stoebe) at Volketswil: a species no model has seen

Branch `plantclef2024`. Code: `scripts/flockenblume_adapt.py` (`table`); queue: `scripts/queues/queue_2026-12-10_flockenblume.sh`, finished 2026-12-10 20:36; tile lists: `splits/flockenblume/`. Copy of `results/flockenblume/k10/table.md`; per cell and draw: `flockenblume_volketswil_cells_2026-12-10.csv`.

The species is labelled on 10 tiles of the flight (draws [1, 2, 3]). Score: F1 of the species on the rest of the flight (every tile of its train, test and val folders minus the training tiles). Cells: mean ± std over the draws (ddof = 1). Fine-tuning starts from the cv3 received model with a new output row; the PlantCLEF head is trained from scratch on a frozen PlantCLEF ViT. The received model itself has no output for the species: its F1 is 0.

## Volketswil: rest of the flight

92 scored tiles with the species (draw 1).

**F1**

| Training tiles | Fine-tuning | PlantCLEF head |
|---|---|---|
| 10 tiles | 0.221±0.179 | 0.216±0.060 |
| + Background | 0.241±0.147 | 0.271±0.104 |
| + Bg & known | 0.150±0.167 | 0.263±0.165 |
| Frozen encoder (+ Bg & known) | 0.127±0.123 | – |

**Precision**

| Training tiles | Fine-tuning | PlantCLEF head |
|---|---|---|
| 10 tiles | 0.183±0.186 | 0.154±0.040 |
| + Background | 0.215±0.141 | 0.232±0.074 |
| + Bg & known | 0.201±0.169 (n=2) | 0.339±0.127 |
| Frozen encoder (+ Bg & known) | 0.128±0.057 (n=2) | – |

**Recall**

| Training tiles | Fine-tuning | PlantCLEF head |
|---|---|---|
| 10 tiles | 0.347±0.158 | 0.381±0.165 |
| + Background | 0.303±0.158 | 0.333±0.165 |
| + Bg & known | 0.189±0.173 | 0.244±0.206 |
| Frozen encoder (+ Bg & known) | 0.249±0.234 | – |

**Per draw (F1)**

| Model | draw 1 | draw 2 | draw 3 |
|---|---|---|---|
| Fine-tuning, 10 tiles | 0.151 | 0.425 | 0.088 |
| Fine-tuning, + Background | 0.163 | 0.410 | 0.149 |
| Fine-tuning, + Bg & known | 0.120 | 0.330 | 0.000 |
| Fine-tuning, Frozen encoder (+ Bg & known) | 0.133 | 0.246 | 0.000 |
| PlantCLEF head, 10 tiles | 0.161 | 0.279 | 0.207 |
| PlantCLEF head, + Background | 0.198 | 0.390 | 0.224 |
| PlantCLEF head, + Bg & known | 0.161 | 0.453 | 0.175 |

**Reference: all labelled tiles of the train folder** (F1 on the test + val folders of the flight; the same tiles for both columns)

| Model | 10 tiles, + Bg & known | All tiles of the train folder | Training tiles |
|---|---|---|---|
| Fine-tuning (draw 1) | 0.083 | 0.578 | 1536 |
| PlantCLEF head (draw 1) | 0.155 | 0.636 | 1536 |

**Pixels of the species: predicted as** (% of its labelled pixels, summed over the draws)

| Model | Background | B. davidii | R. typhina | R. japonica | B. orientalis | S. inaequidens | A. altissima | C. stoebe |
|---|---|---|---|---|---|---|---|---|
| Received (k = 0) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Fine-tuning, 10 tiles | 65.8 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 34.2 |
| Fine-tuning, + Background | 70.3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 29.7 |
| Fine-tuning, + Bg & known | 81.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.6 | 0.0 | 18.2 |
| Fine-tuning, Frozen encoder (+ Bg & known) | 76.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 24.0 |
| PlantCLEF head, 10 tiles | 62.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 37.4 |
| PlantCLEF head, + Background | 67.4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 32.6 |
| PlantCLEF head, + Bg & known | 75.8 | 0.3 | 0.0 | 0.0 | 0.3 | 0.0 | 0.0 | 23.6 |

**False alarms** (% of all scored pixels)

| Model | predicted as a known species, wrongly | predicted as the new species, wrongly |
|---|---|---|
| Received (k = 0) | 0.063 | 0.000 |
| Fine-tuning, 10 tiles | 0.000 | 0.229 |
| Fine-tuning, + Background | 0.000 | 0.124 |
| Fine-tuning, + Bg & known | 0.045 | 0.099 |
| Fine-tuning, Frozen encoder (+ Bg & known) | 0.041 | 0.156 |
| PlantCLEF head, 10 tiles | 0.000 | 0.189 |
| PlantCLEF head, + Background | 0.000 | 0.097 |
| PlantCLEF head, + Bg & known | 0.068 | 0.041 |

## Cost (+ Bg & known, mean per run)

| Model | Training tiles | Training time |
|---|---|---|
| Fine-tuning | 510 | 3.8 min |
| PlantCLEF head | 510 | 2.0 min |

