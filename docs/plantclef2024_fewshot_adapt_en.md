# Species adaption (task 2) with the frozen PlantCLEF encoder: results on Max's split (2026-12-03)

Branch `plantclef2024`. Code: `fewshot_probe.py adapt` ([fewshot_probe.py](../fewshot_probe.py)). Queue:
[queue_2026-12-02_adapt_max.sh](../scripts/queues/queue_2026-12-02_adapt_max.sh), finished 2026-12-03 13:02, every
step exit 0. Earlier few-shot work (leave-one-species-out): [plantclef2024_fewshot_en.md](plantclef2024_fewshot_en.md).

**Where the numbers come from:** `results/fewshot/adapt/cv3_<backbone>_k10/compare_max.txt`, copied to
[plantclef2024_fewshot_results/](plantclef2024_fewshot_results/) as `adapt_max_cv3_pc24_k10_2026-12-03.txt/.csv` and
`adapt_max_cv3_dinov2_k10_2026-12-03.txt/.csv`. Max's scores are read from the test passes of his runs in the shared
`lightning_logs`. Statements marked **[hypothesis]** are interpretations, not results.

---

## 0. Conclusions

1. **On Max's task 2 split, a linear head on the frozen PlantCLEF ViT is on average better than fine-tuning the
   MiT-b2 base.** Mean new-species F1 on the rest of the adapted flight, 9 cells of cv3, k = 10 tiles:
   PlantCLEF head **0.516**, Max's fine-tune **0.349**. Higher in 7 of 9 cells, equal in one (0.678 vs 0.678), lower
   in one (0.727 vs 0.761). In the layout of the presentation table (8 cells, mean of the species): **0.572 vs 0.410**.
2. **The gain is where the fine-tune breaks down, and it is a precision gain.** In the four cells where the fine-tune
   is below 0.10 (B. davidii at Basel and Dornach, S. inaequidens, R. japonica at Dornach) its recall is 0.31–0.95 but
   its precision 0.01–0.05: it paints the new species over other things. The head reaches 0.21–0.36 there. Where the
   fine-tune works (A. altissima, B. orientalis) the two are about equal.
3. **The plant pre-training matters, not just "a ViT".** DINOv2 with the same head and the same tiles: **0.412**.
   PlantCLEF is higher in all 9 cells (by 0.001 to 0.29, mean +0.10). DINOv2 is still above the fine-tune on average
   (0.412 vs 0.349, higher in 6 of 9).
4. **Both few-shot methods stay below the received model**, which was trained with full labels of all six species at
   the other sites and has seen nothing of these flights: **0.680** (0.674 in the presentation layout). The head is
   below it in all 9 cells. In the three cells with many test tiles (≥ 170 tiles with the species) the head is close:
   0.206 / 0.678 / 0.695 vs 0.219 / 0.736 / 0.729.
5. **The head does not carry over to the other flights of the same site as well:** 0.303 on the other flights vs 0.516
   on the rest of the adapted flight. B. orientalis at Dornach falls from 0.678 to 0.000 (section 3.4).
6. **Main limitations:** one fold (cv3), 9 cells, 6 of them with ≤ 21 test tiles containing the species; Max's
   fine-tune has one seed; our 3 draws vary only the source tiles, not the 10 tiles of the new species.

## 1. Method: the problem, why this approach, how it works

### 1.1 The problem

The scenario of task 2 (species adaption): a model has been trained on a set of sites but has never seen one species.
A new flight contains that species, and an annotator has labelled **10 tiles** of it. Can the model find the species
on the rest of the flight with only these 10 tiles?

Max's approach is the standard one: take a U-Net + MiT-b2 base that never saw the species and keep training it
(fine-tune) on the 10 tiles for 500 steps. We take another route: **the encoder is not touched at all, and only a
linear classification head is trained on its features.**

### 1.2 Why a frozen encoder + linear head instead of fine-tuning

1. **Ten tiles cannot support a large network.** The U-Net + MiT-b2 has more than 20 million parameters. Updated with
   10 tiles, it easily learns "what these tiles look like" instead of "what the species looks like". The earlier
   leave-one-species-out experiments showed this: a fine-tuned MiT-b2 reached only 0.21 on B. davidii. The linear head
   has about 28,000 trainable parameters (section 1.3), can memorise far less, and so overfits less.
2. **The score of a linear head measures the features.** The head cannot change the features; it can only cut the
   feature space with a plane. If one cut separates the new species, the encoder's features already hold "which plant
   is this"; if not, no amount of head training helps. So the method is also a measurement: is the species in the
   features?
3. **The PlantCLEF encoder has a reason to "know" these species already.** It is a DINOv2 ViT-B/14 fine-tuned for
   classification on about 1.4 million Pl@ntNet plant photos of 7,806 species, and all six of our species are among
   them. The species is new to our segmentation data, not to this encoder. The experiment asks whether knowledge from
   close-up plant photos can be brought out on drone images with 10 tiles. MiT-b2 is pre-trained on ImageNet, has no
   such plant knowledge, and has to learn the species from the 10 tiles.
4. **It is cheap.** No base has to be trained per species; one head trains in about 2 minutes (1530–1740 steps), and
   all heads of a flight share one feature extraction.

### 1.3 How it works, step by step

1. **Windows through the encoder.** The image is cut into 512 × 512 windows (padded to 518, a multiple of 14) and
   passed through the frozen ViT-B/14. The ViT splits a window into patches of 14 × 14 pixels and turns each into a
   768-dimensional vector (token): 37 × 37 tokens per window.
2. **Four layers concatenated.** The tokens after blocks 3, 6, 9 and 12 are concatenated along the channels:
   4 × 768 = 3072 dimensions per token. Early blocks carry texture and colour, late blocks carry semantics ("which
   plant"); the head decides which to use.
3. **Linear head.** BatchNorm + 1 × 1 convolution with 7 outputs (background + six species). A 1 × 1 convolution is a
   linear classifier applied to each token on its own (7 hyperplanes); the BatchNorm only brings the four layers to
   the same scale. Trainable parameters: 3072 × 7 + 7 (convolution) + 2 × 3072 (BatchNorm) ≈ 28,000.
4. **Back to pixels.** The 37 × 37 class scores are upsampled bilinearly to pixel resolution and compared with the
   labels.
5. **Training.** Only the head is updated: focal loss (for the class imbalance, background dominates), AdamW, learning
   rate 1e-3 with cosine decay, batch size 8, 30 epochs. Augmentation and sampling are those of the 512 baseline
   config. No gradient flows into the encoder.
6. **Prediction.** A test tile goes through the encoder in sliding 512 windows, the window outputs are merged back
   into the tile, and each pixel gets the class with the highest score.

So the prediction for a token depends only on the 3072 features the encoder gives it. All the head learns is which
direction in feature space is the species.

### 1.4 Why the training set holds more than the 10 tiles

The head is a 7-class softmax and must also learn what is *not* the new species. With only the 10 tiles it would call
everything that looks like a plant the new species. Each head is therefore trained on:

- **the 10 tiles of the new species** (from the adapted flight, with all their labels);
- **50 tiles of every other species + 200 background-only tiles** (replay) from the cv3 training sites, **leaving out
  every site group that contains the new species**.

Leaving those site groups out keeps the comparison fair: this is exactly the data Max's base was trained on, so both
methods have seen the same labels of the new species, the 10 tiles and nothing else. The replay tiles are drawn anew
for each seed; this is what "3 draws" means in the tables.

### 1.5 The four methods and the question each answers

| Method | What it is | Question |
|---|---|---|
| PlantCLEF head | Frozen PlantCLEF ViT + linear head, 10 tiles | Our method |
| DINOv2 head | Same structure and tiles, with the DINOv2 that was not fine-tuned on plants | Is it the plant pre-training, or would any ViT do? The PlantCLEF model was fine-tuned from DINOv2, so the two differ in this step only |
| Max's fine-tune | U-Net + MiT-b2 base without the species, same 10 tiles, 500 steps | What the standard approach reaches |
| Received | The received cv3 model, trained with full labels of all six species | Upper reference: what if the species had full labels at other sites? Not a few-shot method |

For the comparison to hold, the 10 tiles of the new species, the test tiles and the scoring are all taken from Max's
runs, not drawn by us (section 1.6).

### 1.6 Setup of this experiment

Split and scoring follow Max's task 2 (branch `origin/fewshot-adaption`), so the tiles are his, not ours.

- **Cells.** 9 species × flight cells on the held-out sites of cv3: Basel_2_3 (A. altissima, B. davidii,
  S. inaequidens), Dornach_1_1 (A. altissima, B. davidii, B. orientalis, R. japonica), Rivera_1_1 (B. davidii),
  Waltenschwil_1_1 (R. japonica).
- **Labels of the new species.** k = 10 tiles of the adapted flight: exactly the tiles of Max's run (its
  `train_tiles.txt`, the tiles of the task 1 cover draw that contain the species). All 10 were found for every cell.
- **Source data.** 50 tiles per other species and 200 background tiles from the cv3 training sites, leaving out every
  site group that contains the new species (what the base of that species was trained on). 398–449 source tiles per
  cell. Seeds 1–3 draw different source tiles.
- **Our method.** Frozen ViT-B/14 (PlantCLEF 2024 or DINOv2), features of blocks 3/6/9/12, one linear head per cell.
  Nothing of the encoder is trained.
- **Max's method.** U-Net + MiT-b2 base trained without the species, fine-tuned for 500 steps on the same 10 tiles
  (run tag `tp05_hlr0.0005_dlr0.0005_steps500`, seed 1, no synthesis).
- **Received.** The received cv3 model (U-Net + MiT-b2, all six species with full labels at the training sites),
  scored on the same tiles. It is a reference, not a few-shot method.
- **Score.** F1 of the new species. Main: the rest of the adapted flight (the flight minus the task 1 tiles).
  Backup: the other flights of the same site.
- **Check.** In all 9 cells our reference pixels per class equal those of Max's test pass, so both were scored on the
  same tiles.

## 2. Results

### 2.1 Per cell (rest of the adapted flight)

"Tiles" = scored tiles that contain the species. PlantCLEF and DINOv2: mean of 3 draws. P / R = precision / recall.

| Species | Flight | Tiles | PlantCLEF head | (P / R) | DINOv2 head | Max fine-tune | (P / R) | Received |
|---|---|---:|---:|---|---:|---:|---|---:|
| A. altissima | Basel_2_3 | 11 | 0.727 | 0.70 / 0.75 | 0.726 | **0.761** | 0.64 / 0.94 | 0.856 |
| B. davidii | Basel_2_3 | 5 | **0.244** | 0.16 / 0.53 | 0.153 | 0.027 | 0.01 / 0.48 | 0.590 |
| S. inaequidens | Basel_2_3 | 243 | **0.206** | 0.18 / 0.25 | 0.164 | 0.085 | 0.05 / 0.31 | 0.219 |
| A. altissima | Dornach_1_1 | 21 | **0.453** | 0.31 / 0.82 | 0.167 | 0.424 | 0.28 / 0.89 | 0.759 |
| B. davidii | Dornach_1_1 | 11 | **0.362** | 0.26 / 0.66 | 0.206 | 0.048 | 0.03 / 0.74 | 0.583 |
| B. orientalis | Dornach_1_1 | 278 | 0.678 | 0.78 / 0.60 | 0.569 | 0.678 | 0.56 / 0.87 | 0.736 |
| R. japonica | Dornach_1_1 | 2 | **0.326** | 0.20 / 0.94 | 0.213 | 0.061 | 0.03 / 0.95 | 0.674 |
| B. davidii | Rivera_1_1 | 174 | **0.695** | 0.67 / 0.73 | 0.594 | 0.574 | 0.74 / 0.47 | 0.729 |
| R. japonica | Waltenschwil_1_1 | 7 | **0.953** | 0.93 / 0.98 | 0.913 | 0.480 | 0.32 / 0.99 | 0.975 |
| **Mean of 9 cells** | | | **0.516** | | 0.412 | 0.349 | | 0.680 |

Bold: the better of the PlantCLEF head and Max's fine-tune. Standard deviation of the PlantCLEF head over the 3 draws:
≤ 0.05 in 7 cells, 0.09 (B. davidii, Dornach) and 0.13 (R. japonica, Dornach, 2 tiles).

### 2.2 Layout of the presentation table

Species × site, only cells with at least 5 scored tiles containing the species (R. japonica at Dornach, 2 tiles, is
left out), then the mean over sites per species and the mean of the species.

| Species | PlantCLEF head | DINOv2 head | Max fine-tune | Received |
|---|---:|---:|---:|---:|
| A. altissima (Basel_2, Dornach_1) | 0.590 | 0.447 | 0.592 | 0.807 |
| B. davidii (Basel_2, Dornach_1, Rivera_1) | 0.434 | 0.318 | 0.217 | 0.634 |
| B. orientalis (Dornach_1) | 0.678 | 0.569 | 0.678 | 0.736 |
| R. japonica (Waltenschwil_1) | 0.953 | 0.913 | 0.480 | 0.975 |
| S. inaequidens (Basel_2) | 0.206 | 0.164 | 0.085 | 0.219 |
| **Mean of species** | **0.572** | 0.482 | 0.410 | 0.674 |

Per site (mean of its cells in this layout):

| Site | PlantCLEF head | DINOv2 head | Max fine-tune | Received |
|---|---:|---:|---:|---:|
| Basel_2 | 0.392 | 0.348 | 0.291 | 0.555 |
| Dornach_1 | 0.498 | 0.314 | 0.383 | 0.693 |
| Rivera_1 | 0.695 | 0.594 | 0.574 | 0.729 |
| Waltenschwil_1 | 0.953 | 0.913 | 0.480 | 0.975 |

### 2.3 Other flights of the same site (backup score)

F1 of the PlantCLEF head, new species, mean of 3 draws. Max's scores on these flights are not in our table.

| Species | Adapted flight | Rest of the flight | Other flights of the site |
|---|---|---:|---:|
| A. altissima | Basel_2_3 | 0.727 | 0.385 |
| B. davidii | Basel_2_3 | 0.244 | 0.073 |
| S. inaequidens | Basel_2_3 | 0.206 | 0.270 |
| A. altissima | Dornach_1_1 | 0.453 | 0.305 |
| B. davidii | Dornach_1_1 | 0.362 | 0.131 |
| B. orientalis | Dornach_1_1 | 0.678 | 0.000 |
| R. japonica | Dornach_1_1 | 0.326 | 0.597 |
| B. davidii | Rivera_1_1 | 0.695 | 0.408 |
| R. japonica | Waltenschwil_1_1 | 0.953 | 0.560 |
| **Mean** | | **0.516** | **0.303** |

DINOv2: 0.412 and 0.270.

## 3. Reading the results

### 3.1 PlantCLEF head vs fine-tune

The mean difference (+0.17) comes mostly from five cells: B. davidii at Basel and Dornach, S. inaequidens,
R. japonica at Dornach and at Waltenschwil. In all five the fine-tune finds the species (recall 0.31–0.99) but with
precision 0.01–0.32, i.e. it predicts the new class on far too many pixels. The head has a higher precision in 8 of 9
cells and a lower recall in 7 of 9. The exception in both directions is B. davidii at Rivera, where the fine-tune is
the cautious one (P 0.74, R 0.47).

**[hypothesis]** With 10 tiles and 500 steps the fine-tuned decoder learns "this flight has the new species" faster
than what the species looks like; a linear head on fixed features has much less room to do so. This would also explain
why the two are equal where the species is large and frequent in the flight (B. orientalis, 278 tiles).

### 3.2 PlantCLEF vs DINOv2

Same head, same tiles, same draws; only the pre-training differs. PlantCLEF is higher in every cell, most at Dornach
(A. altissima 0.453 vs 0.167, B. davidii 0.362 vs 0.206). This agrees with the leave-one-species-out result
(0.439 vs 0.366 at k = 10).

### 3.3 Distance to the received model

The received model is the reference for "what if the species had full labels elsewhere": 0.680. No cell of either
few-shot method reaches it. For the head the distance is small where there are many test tiles (cells with 174–278
tiles: 0.01–0.06 below) and large in the small cells (B. davidii at Basel: 0.244 vs 0.590, 5 tiles). With 2–11 tiles
a cell's F1 depends on very few objects, so the small cells should not be read one by one.

### 3.4 Other flights of the site

The head loses about 0.2 on the other flights of the same site (0.516 → 0.303), although it is the same place. For
B. orientalis at Dornach it finds nothing in Dornach_1_2: of 17.1 M reference pixels, at most about 200 are predicted
as B. orientalis and nearly all the rest as background, for both backbones and all three draws. So this is not noise.
**[hypothesis]** The species looks different in that flight (season, flowering), and 10 tiles from one flight only
cover one appearance. This matches the earlier finding that 10 tiles from a single flight are worth much less than 10
tiles spread over sites (0.287 vs 0.439).

## 4. Limitations

1. One fold (cv3) and 9 cells. Six cells have ≤ 21 scored tiles with the species, three have ≤ 7.
2. Max's fine-tune is one run per cell (seed 1). Our standard deviation covers the draw of the source tiles only; the
   10 tiles of the new species are fixed by Max's task 1 draw.
3. The fine-tune compared here is the variant without synthesis. Results of Max's synthesis runs were not in the
   shared directory on 2026-12-03.
4. The head is scored on the new species only here. Its score on the known species is weak in the earlier experiments
   (about 0.45) and was not looked at again.
5. No comparison with Max on the other flights of the site.

## 5. Reproduce

```bash
nvidia-smi
tmux new -s adapt
GPU=0 bash scripts/queues/queue_2026-12-02_adapt_max.sh     # ~4 h; finished jobs are skipped on a rerun
```

Steps and durations of the run of 2026-12-03: dry run (CPU), smoke test, PlantCLEF heads + received model (157 min),
DINOv2 heads (87 min). Status: `lightning_logs/queue_2026-12-02_adapt_max/status.txt`.
