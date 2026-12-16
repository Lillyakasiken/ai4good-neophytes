#!/usr/bin/env bash
# Task 2 final tables, A2 (PlantCLEF ablation; splits/task2/README.md): 12 cells x 3 draws
# x 3 variants (k10, bg, bgknown) = 108 linear heads on the frozen PlantCLEF ViT, trained on
# exactly the tiles of the A1 fine-tuning runs and scored as they are (the flight minus the
# cover tiles of the draw). See scripts/task2_a2_plantclef.py.
#
#   0. dry run (CPU): every list against the folders and against the A1 job list
#   1. smoke test (one flight, a few steps and test batches; nothing is kept)
#   2. the heads + their scores          3. table_a2.md (CPU)
#
#     nvidia-smi
#     tmux new -s a2 ; GPU=0 bash scripts/queues/queue_2026-12-07_task2_a2.sh
#
# One GPU: ~5-7 h (a head ~2 min, then one test pass per flight). Two GPUs, half the heads
# each (~3-3.5 h), in two tmux sessions:
#     GPU=0 LANE=a FLIGHTS="Dornach_1_1 Rivera_1_1 Waltenschwil_1_1 Aarau_1_1" bash scripts/queues/queue_2026-12-07_task2_a2.sh
#     GPU=1 LANE=b FLIGHTS="Basel_2_3 Aarau_2_2 Sion_1_1 Rueti_1_1"            bash scripts/queues/queue_2026-12-07_task2_a2.sh
#
# Env: GPU (default 0); LANE (default all) names the logs and done markers; FLIGHTS
# (default: all 8); DRAWS (default "1 2 3"); REF=1 also scores the received model of the
# fold in our pass (~30 GiB instead of ~12 GiB; without it the Received column is read from
# the A1 queue, which scored it on the same tiles).
# Rerunning resumes: finished jobs (*.done) are skipped, an interrupted run keeps its
# trained heads and its fully scored flights.
# Logs: lightning_logs/queue_2026-12-07_task2_a2/ (status.txt for the overview).
# Results: results/task2_a2/pc24/table_a2.md, cells.csv, <species>_<flight>_d<d>_<variant>.json.

set -u

GPU=${GPU:-0}
LANE=${LANE:-all}
FLIGHTS=${FLIGHTS:-}
DRAWS=${DRAWS:-"1 2 3"}
REF=${REF:-0}
BACKBONE=${BACKBONE:-pc24}
export CUDA_VISIBLE_DEVICES=$GPU

CONDA_ENV=/zfs/ai4good/groups/neophytes/miniforge3/envs/ai4good-neophytes
QUEUE_DIR=lightning_logs/queue_2026-12-07_task2_a2
OUT=results/task2_a2/$BACKBONE
NEED_GIB=12
[ "$REF" = 1 ] && NEED_GIB=32

source /zfs/ai4good/groups/neophytes/miniforge3/etc/profile.d/conda.sh
conda activate "$CONDA_ENV"
cd "$(dirname "$0")/../.."
mkdir -p "$QUEUE_DIR" "$OUT"

log() { echo "$(date '+%F %T')  [$LANE] $*" | tee -a "$QUEUE_DIR/status.txt"; }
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

A2=(python scripts/task2_a2_plantclef.py run --backbone "$BACKBONE" --draws $DRAWS)
[ -n "$FLIGHTS" ] && A2+=(--flights $FLIGHTS)
[ "$REF" = 1 ] && A2+=(--received)
SMOKE_FLIGHT=${FLIGHTS%% *}
SMOKE_FLIGHT=${SMOKE_FLIGHT:-Rivera_1_1}

# %% 0. every tile list against the folders and the A1 job list (CPU)
run_job "dry_run_$LANE" 0 "${A2[@]}" --dry_run || stop "dry run failed, see $QUEUE_DIR/dry_run_$LANE.log"
grep -E "^identical|^A1 job list|^[0-9]+ heads|^[A-Z][A-Za-z]+_[0-9]+_[0-9]+ d[0-9]|^  [A-Z]_[a-z]+ d[0-9]" \
    "$QUEUE_DIR/dry_run_$LANE.log" | tee -a "$QUEUE_DIR/status.txt"

# %% 1. smoke test: one flight, draw 1, a few steps and test batches (nothing is kept)
SMOKE=(python scripts/task2_a2_plantclef.py run --backbone "$BACKBONE" --flights "$SMOKE_FLIGHT" --draws 1
       --max_steps 20 --max_test_batches 5 --out "$QUEUE_DIR/smoke_out_$LANE")
[ "$REF" = 1 ] && SMOKE+=(--received)
run_job "smoke_$LANE" "$NEED_GIB" "${SMOKE[@]}" || stop "smoke test failed, see $QUEUE_DIR/smoke_$LANE.log"
grep -E "RECEIVED MODEL NOT SCORED" "$QUEUE_DIR/smoke_$LANE.log" | tee -a "$QUEUE_DIR/status.txt"

# %% 2. the heads and their scores (the run ends with the table of what is there)
run_job "a2_$LANE" "$NEED_GIB" "${A2[@]}" --out "$OUT" || stop "a2 failed, see $QUEUE_DIR/a2_$LANE.log"

# %% 3. the table over every lane's results (CPU)
python scripts/task2_a2_plantclef.py table --backbone "$BACKBONE" --out "$OUT" > "$QUEUE_DIR/table_$LANE.log" 2>&1 \
    || stop "table failed, see $QUEUE_DIR/table_$LANE.log"
sed -n '/^## Table A2: PlantCLEF ablation (F1)/,/^## Table A2, precision/p' "$OUT/table_a2.md" | tee -a "$QUEUE_DIR/status.txt"
grep -E "^Scored tiles|^Mean \|Δ\||INCOMPLETE" "$OUT/table_a2.md" | sort -u | tee -a "$QUEUE_DIR/status.txt"

log "queue finished"
