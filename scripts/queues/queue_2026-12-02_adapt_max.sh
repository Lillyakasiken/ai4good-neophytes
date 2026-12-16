#!/usr/bin/env bash
# Queue of Wed 2026-12-02: species adaption with the PlantCLEF encoder on Max's task 2
# split (origin/fewshot-adaption), for the two tables of the final presentation.
#
# Per species x flight cell of the cv3 held-out sites (the 9 cells of Max's
# queue_2026-11-25_novel_cover): a linear head on the frozen ViT, trained on exactly the
# k = 10 tiles of Max's run (its train_tiles.txt) + 50 tiles per other species and 200
# background tiles of the training sites without the species. Scored as Max scores:
#   main    the rest of the adapted flight (the flight minus the task 1 tiles)
#   backup  the other flights of the same site
# See `fewshot_probe.py adapt` (top of the file).
#
#   0. dry run (CPU): the tiles of every cell          1. smoke test (one flight, minutes)
#   2. PlantCLEF heads, source draws 1-3, + the received cv3 model on the same tiles
#   3. DINOv2 heads, same tiles (is it the plant pre-training or any ViT?)
#
#     nvidia-smi
#     tmux new -s adapt ; GPU=0 bash scripts/queues/queue_2026-12-02_adapt_max.sh
#
# GPU: the probes need ~12 GiB; step 2 also runs the received MiT-b2 on whole tiles
# (~30 GiB in all; REF=0 leaves it out and step 2 needs 12 GiB). Every job waits until
# the GPU has its memory free. ~2-3 h in total.
# Logs: lightning_logs/queue_2026-12-02_adapt_max/ (status.txt for the overview).
# Rerunning skips finished jobs (*.done); an interrupted job keeps its trained heads.
# Results: results/fewshot/adapt/cv3_<backbone>_k10/compare_max.txt (+ .csv).

set -u

GPU=${GPU:-0}
REF=${REF:-1}
K=${K:-10}
SEEDS=${SEEDS:-"1 2 3"}
export CUDA_VISIBLE_DEVICES=$GPU

CONDA_ENV=/zfs/ai4good/groups/neophytes/miniforge3/envs/ai4good-neophytes
QUEUE_DIR=lightning_logs/queue_2026-12-02_adapt_max
OUT=results/fewshot/adapt
MAX_LOGS=/zfs/ai4good/groups/neophytes/lightning_logs
# # the received cv3 model (course recipe, all six species in training): the reference
RECEIVED=$MAX_LOGS/20261013_002801.261406_np_cv3_Unet_mit_b2_512_s42/checkpoints/best_epoch=29.ckpt
PROBE_GIB=12
REF_GIB=32

source /zfs/ai4good/groups/neophytes/miniforge3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"
cd "$(dirname "$0")/../.."
mkdir -p "$QUEUE_DIR" "$OUT"

log() { echo "$(date '+%F %T')  $*" | tee -a "$QUEUE_DIR/status.txt"; }
is_done() { [ -f "$QUEUE_DIR/$1.done" ]; }
stop() { log "STOP  $*"; exit 1; }
free_gib() { echo $(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' ') / 1024 )); }

wait_for_gpu() {
    while [ "$(free_gib)" -lt "$1" ]; do
        echo "$(date '+%F %T')  GPU $GPU has $(free_gib) GiB free, waiting for $1 GiB ..."
        sleep 300
    done
}

# run_job <name> <min free GiB> <command...>
run_job() {
    local name=$1 need=$2; shift 2
    if is_done "$name"; then log "SKIP  $name (done)"; return 0; fi
    [ "$need" -gt 0 ] && wait_for_gpu "$need"
    log "START $name: $*"
    local t0=$SECONDS
    "$@" < /dev/null > "$QUEUE_DIR/$name.log" 2>&1
    local rc=$?
    log "END   $name: exit $rc, $(((SECONDS - t0) / 60)) min"
    [ $rc -eq 0 ] && touch "$QUEUE_DIR/$name.done"
    return $rc
}

ADAPT=(python fewshot_probe.py adapt --fold cv3 --k "$K" --max_logs "$MAX_LOGS")

# %% 0. the tiles of every cell (CPU): k tiles found, source tiles, scored tiles
run_job dry_run 0 "${ADAPT[@]}" --backbone pc24 --dry_run || stop "dry run failed, see $QUEUE_DIR/dry_run.log"
grep -E "^[A-Z][A-Za-z]+_[0-9]+_[0-9]+: |^  [A-Z]_[a-z]+: |NOTE" "$QUEUE_DIR/dry_run.log" | tee -a "$QUEUE_DIR/status.txt"

# %% 1. smoke test: one flight, a few steps and test batches (nothing is kept)
REF_ARGS=() NEED=$PROBE_GIB
if [ "$REF" = 1 ] && [ -f "$RECEIVED" ]; then REF_ARGS=(--ref_ckpts "received=$RECEIVED"); NEED=$REF_GIB; fi
run_job smoke "$NEED" "${ADAPT[@]}" --backbone pc24 --flights Rivera_1_1 --seeds 1 "${REF_ARGS[@]}" \
    --max_steps 20 --max_test_batches 5 --out "$QUEUE_DIR/smoke_out" || stop "smoke test failed"

# %% 2. PlantCLEF heads (+ the received model on the same tiles)
run_job adapt_pc24 "$NEED" "${ADAPT[@]}" --backbone pc24 --seeds $SEEDS --method adapt_pc24 "${REF_ARGS[@]}" \
    --out "$OUT/cv3_pc24_k$K" || stop "adapt_pc24 failed"
sed -n '/^Species adaption/,$p' "$QUEUE_DIR/adapt_pc24.log" | tee -a "$QUEUE_DIR/status.txt"

# %% 3. DINOv2 heads on the same tiles
run_job adapt_dinov2 "$PROBE_GIB" "${ADAPT[@]}" --backbone dinov2 --seeds $SEEDS --method adapt_dinov2 \
    --out "$OUT/cv3_dinov2_k$K" || stop "adapt_dinov2 failed"
sed -n '/^all cells/,$p' "$QUEUE_DIR/adapt_dinov2.log" | tee -a "$QUEUE_DIR/status.txt"

log "queue finished"
