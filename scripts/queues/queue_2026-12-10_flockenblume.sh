#!/usr/bin/env bash
# Flockenblume (Centaurea stoebe) at Volketswil: the task 2 protocol on a species no model
# has seen (splits/flockenblume/README.md, scripts/flockenblume_adapt.py). Per draw: 3
# PlantCLEF heads (10 tiles, + Background, + Bg & known), 4 fine-tuning runs of the cv3
# received model (the same three + frozen encoder) and the received model itself (k = 0),
# all scored in one pass over the rest of the flight.
#
#   0. prepare (CPU): mask values of the site, tile statistics, tile lists
#   1. dry run (CPU): the lists against the folders
#   2. smoke test (GPU, minutes; nothing is kept)
#   3. the models + their scores, draw by draw      4. table.md (CPU)
#   5. FULL=1: the reference with all labelled tiles of the train folder (draw 1)
#
#     nvidia-smi
#     tmux new -s fb ; GPU=0 bash scripts/queues/queue_2026-12-10_flockenblume.sh
#
# One GPU: about 1 h per draw (an estimate: heads ~2 min each, fine-tuning ~4 min each, then
# the scoring pass over the 2165 tiles of the site with 9 models), ~3 h for the three draws.
# Two GPUs, in two tmux sessions (start b after a has
# passed step 1, or a second prepare would only repeat the first):
#     GPU=0 LANE=a DRAWS="1 2"        bash scripts/queues/queue_2026-12-10_flockenblume.sh
#     GPU=1 LANE=b DRAWS="3" FULL=1   bash scripts/queues/queue_2026-12-10_flockenblume.sh
#
# Env: GPU (default 0); LANE (default all) names the logs and done markers; DRAWS (default
# "1 2 3"); K (default 10); FULL=1 adds step 5; NEW_VALUE = pixel value of the species in
# the masks, only if prepare cannot tell (it then stops and lists the values it found).
# Rerunning resumes: finished jobs (*.done) are skipped, an interrupted run keeps its
# trained models and its scored draws.
# Logs: lightning_logs/queue_2026-12-10_flockenblume/ (status.txt for the overview).
# Results: results/flockenblume/k<K>/table.md, cells.csv, one JSON per model.

set -u

GPU=${GPU:-0}
LANE=${LANE:-all}
DRAWS=${DRAWS:-"1 2 3"}
K=${K:-10}
FULL=${FULL:-0}
NEW_VALUE=${NEW_VALUE:-}
export CUDA_VISIBLE_DEVICES=$GPU

CONDA_ENV=/zfs/ai4good/groups/neophytes/miniforge3/envs/ai4good-neophytes
QUEUE_DIR=lightning_logs/queue_2026-12-10_flockenblume
OUT=results/flockenblume/k$K
NEED_GIB=32   # whole 2048 px tiles through the U-Nets at batch 2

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

FB=(python scripts/flockenblume_adapt.py)
RUN=("${FB[@]}" run --k "$K" --draws $DRAWS)

# %% 0. the site: mask values, tile statistics, tile lists (CPU; every draw, so that the
# %%    lists are the same whichever lane writes them)
PREP=("${FB[@]}" prepare --k "$K" --draws 1 2 3)
[ -n "$NEW_VALUE" ] && PREP+=(--new_value "$NEW_VALUE")
run_job "prepare_k$K" 0 "${PREP[@]}" || { tail -n 12 "$QUEUE_DIR/prepare_k$K.log" | tee -a "$QUEUE_DIR/status.txt"
                                           stop "prepare failed, see $QUEUE_DIR/prepare_k$K.log"; }
grep -E "^[0-9]+ tiles under|^mask values|^tile sizes|^images:|^flight |^WARNING|^NOTE|^# draw|^# extras" \
    "$QUEUE_DIR/prepare_k$K.log" | tee -a "$QUEUE_DIR/status.txt"

# %% 1. the lists against the folders (CPU)
run_job "dry_run_$LANE" 0 "${RUN[@]}" --dry_run || stop "dry run failed, see $QUEUE_DIR/dry_run_$LANE.log"
grep -E "^[0-9]+ cells|^pool:|^[A-Za-z]+_[0-9]+_[0-9]+ d[0-9]|^[A-Za-z]+ d[0-9]" "$QUEUE_DIR/dry_run_$LANE.log" \
    | tee -a "$QUEUE_DIR/status.txt"

# %% 2. smoke test: draw ${DRAWS%% *}, a few steps and test batches (nothing is kept)
run_job "smoke_$LANE" "$NEED_GIB" "${FB[@]}" run --k "$K" --draws "${DRAWS%% *}" --max_steps 20 --max_test_batches 5 \
    --out "$QUEUE_DIR/smoke_out_$LANE" || stop "smoke test failed, see $QUEUE_DIR/smoke_$LANE.log"

# %% 3. the models and their scores, draw by draw (the run ends with the table of what is there)
run_job "run_$LANE" "$NEED_GIB" "${RUN[@]}" --out "$OUT" || stop "run failed, see $QUEUE_DIR/run_$LANE.log"

# %% 5. reference: every labelled tile of the train folder, scored on the test + val folders
if [ "$FULL" = 1 ]; then
    run_job "full_$LANE" "$NEED_GIB" "${FB[@]}" run --k "$K" --draws 1 --head_variants full --ft_variants full \
        --no_received --out "$OUT" || log "full reference failed, see $QUEUE_DIR/full_$LANE.log"
fi

# %% 4. the table over every lane's results (CPU)
"${FB[@]}" table --k "$K" --out "$OUT" > "$QUEUE_DIR/table_$LANE.log" 2>&1 \
    || stop "table failed, see $QUEUE_DIR/table_$LANE.log"
sed -n '/^\*\*F1\*\*/,/^\*\*Precision\*\*/p' "$OUT/table.md" | grep -v "^\*\*Precision" | tee -a "$QUEUE_DIR/status.txt"

log "queue finished"
