#!/usr/bin/env bash
# Task 1 final tables (site adaption; splits/task1/README.md and docs/fewshot_site_adoption.md):
# 20 flights x 3 draws x 4 variants (k10, bg, bgknown, frz) = 240 fine-tunes, each scored
# on the rest of its flight; the same tile lists and step counts for 180 PlantCLEF heads
# (k10, bg, bgknown); plus the received model of the flight's fold on the same tiles,
# per flight and draw (60 passes). Received scores run first. Fine-tunes and PlantCLEF
# then share the GPUs: each worker takes the next unfinished job when its GPU has
# no load and at least MIN_FREE_GIB GiB free. A few GiB held by another process
# does not block it.
#
#   tmux new -s task1
#   bash scripts/queues/queue_2026-12-06_task1.sh
#
# WANDB_API_KEY is read from .env in the repo root. The script exits before any job
# if that key cannot open the W&B account.
# Env: GPUS (default "0 1"); AFTER = a queue status file to wait for ("queue finished");
# DRAWS (default "1 2 3"); VARIANTS (default "k10 bg bgknown frz"; frz is fine-tuning
# only); MIN_FREE_GIB (default 36). Rerunning resumes: trained fine-tunes (log with
# "Training finished"), scored jobs (map.txt) and finished PlantCLEF heads (metrics
# json) are skipped. Logs, tile lists, status, map: lightning_logs/queue_2026-12-06_task1/.
# This script does not start itself.

# # ~/.bashrc and conda use unset variables: source them before set -u
source ~/.bashrc
source /zfs/ai4good/groups/neophytes/miniforge3/etc/profile.d/conda.sh
conda activate /zfs/ai4good/groups/neophytes/miniforge3/envs/ai4good-neophytes
set -u

GPUS=${GPUS:-"0 1"}
DRAWS=${DRAWS:-"1 2 3"}
VARIANTS=${VARIANTS:-"k10 bg bgknown frz"}
AFTER=${AFTER:-}
MIN_FREE_GIB=${MIN_FREE_GIB:-36}

cd "$(dirname "$0")/../.."
QUEUE_DIR=lightning_logs/queue_2026-12-06_task1
PENDING=$QUEUE_DIR/pending.tsv
mkdir -p "$QUEUE_DIR"
touch "$QUEUE_DIR/map.txt"
exec 9>>"$QUEUE_DIR/queue.lock"

if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

log_status() { echo "$(date '+%F %T')  $*" | flock 9 tee -a "$QUEUE_DIR/status.txt"; }

append_map() { echo "$1" | flock 9 tee -a "$QUEUE_DIR/map.txt" >/dev/null; }

# # usable when the card is not under load and still has MIN_FREE_GIB GiB free.
# # a few GiB already held does not count as busy.
wait_for_gpu() {
    local used util free ticks=0
    while true; do
        read -r used util free < <(nvidia-smi --query-gpu=memory.used,utilization.gpu,memory.free \
            --format=csv,noheader,nounits -i "$GPU" < /dev/null \
            | awk -F',' '{gsub(/ /,"",$1); gsub(/ /,"",$2); gsub(/ /,"",$3); print $1, $2, $3}')
        if [ "$free" -ge $((MIN_FREE_GIB * 1024)) ] && [ "$util" = 0 ]; then
            return
        fi
        if [ $((ticks % 10)) -eq 0 ]; then
            echo "$(date '+%F %T')  GPU $GPU has $((free / 1024)) GiB free (${used} MiB used, util ${util}%), waiting for ${MIN_FREE_GIB} GiB free and no load"
        fi
        ticks=$((ticks + 1))
        sleep 30
    done
}

# # one line, under the lock, so two workers cannot take the same job
pop_job() {
    flock 9 bash -c '
        p=$1
        [ -s "$p" ] || exit 1
        head -n 1 "$p"
        tail -n +2 "$p" > "$p.next" && mv "$p.next" "$p"
    ' _ "$PENDING"
}

if [ -n "$AFTER" ]; then
    log_status "waiting for $AFTER to finish"
    until grep -q "queue finished" "$AFTER" 2>/dev/null; do sleep 300; done
fi

if ! wandb_user=$(python -c 'import os
key = os.environ.get("WANDB_API_KEY", "")
if not key:
    raise SystemExit("WANDB_API_KEY is empty (expected in .env)")
os.environ["WANDB_QUIET"] = "true"
from scripts.wandb_compat import install
install()
import wandb
run = wandb.init(project="ai4good-neophytes", name="task1-login-check", job_type="check")
entity = run.entity
wandb.finish()
print(entity)' | tail -1); then
    log_status "W&B check failed; no jobs started"
    exit 1
fi
log_status "W&B check ok: $wandb_user"

# # the received models (one per course fold, seed 42) live in other worktrees' lightning_logs:
# # copy their checkpoints here, so that test.py finds them and writes its scores into this worktree
G=/zfs/ai4good/groups/neophytes
for run in $(python -c "from scripts.task1_jobs import RECEIVED; print(' '.join(RECEIVED.values()))"); do
    if ls lightning_logs/"$run"/checkpoints/best_epoch=*.ckpt > /dev/null 2>&1; then continue; fi
    src=$(ls -d "$G/lightning_logs/$run" "$G/mzehnde/ai4good-neophytes-fewshot/lightning_logs/$run" 2>/dev/null | head -1)
    if [ -z "$src" ]; then log_status "NO RECEIVED RUN $run"; exit 1; fi
    mkdir -p lightning_logs/"$run"/checkpoints
    cp "$src"/checkpoints/best_epoch=*.ckpt lightning_logs/"$run"/checkpoints/
done

python scripts/task1_jobs.py --out "$QUEUE_DIR" || { log_status "job list failed"; exit 1; }

score() {   # $1 job name, $2 run dir name, $3 ckpt_type, $4 year, $5 flight, $6 excluded tiles, $7 data_name
    local fd=../data/Neophytes/$4/$5
    if grep -q "^$1 " "$QUEUE_DIR/map.txt"; then return; fi
    wait_for_gpu
    log_status "START $1 on GPU $GPU: $2"
    python test.py +experiment=adapt_eval exp_name="$2" ckpt_type="$3" \
        data=neophytes_split_cv3_test data.data_name="$7" \
        "data.image_dir.test=['$fd/train','$fd/test','$fd/val']" data.exclude_tiles="$6" \
        < /dev/null > "$QUEUE_DIR/$1.log" 2>&1
    local rc=$?
    log_status "END   $1 on GPU $GPU: exit $rc"
    if [ $rc -eq 0 ]; then
        local tdir
        tdir=$(ls -td lightning_logs/"$2"/test_*_"$7"_* 2>/dev/null | head -1)
        append_map "$1 $2 ${tdir##*/}/quantitative/metrics_semseg.json"
    fi
}

run_pc() {  # kind job fold fl year draw variant tiles excl steps ...
    local job=$2 fold=$3 fl=$4 year=$5 d=$6 v=$7 tiles=$8 excl=$9 steps=${10}
    local name="np_${fold}_adapt_${fl}_a1${v}_d${d}"
    local metrics="lightning_logs/pc_${name}/quantitative/metrics_semseg.json"
    if [ -f "$metrics" ]; then
        log_status "SKIP  $job (scored)"
    else
        wait_for_gpu
        log_status "START $job on GPU $GPU ($steps steps)"
        python scripts/task1_plantclef.py --tiles "$tiles" --excl "$excl" --steps "$steps" \
            --seed "$d" --year "$year" --flight "$fl" --name "$name" \
            < /dev/null > "$QUEUE_DIR/$job.log" 2>&1
        log_status "END   $job on GPU $GPU: exit $?"
    fi
    if [ -f "$metrics" ] && ! grep -q "^$job " "$QUEUE_DIR/map.txt"; then
        append_map "$job pc_${name} quantitative/metrics_semseg.json"
    fi
}

run_ft() {
    local job=$2 fold=$3 fl=$4 year=$5 d=$6 v=$7 tiles=$8 excl=$9 steps=${10} received=${11} train_dirs=${12}
    local frz=false run rc ckpt
    if grep -q "Training finished" "$QUEUE_DIR/$job.log" 2>/dev/null; then
        log_status "SKIP  $job (trained)"
    else
        [ "$v" = frz ] && frz=true
        ckpt=$(ls lightning_logs/"$received"/checkpoints/best_epoch=*.ckpt | head -1)
        wait_for_gpu
        log_status "START $job on GPU $GPU ($(wc -l < "$tiles") tiles, $steps steps)"
        python train.py +experiment=adapt_site_a1 data.adapt_fold="$fold" \
            data.adapt_flight="$fl" data.a1_variant="$v" data.a1_draw="$d" \
            data.few_shot_tiles="$tiles" model.max_steps="$steps" model.freeze_encoder=$frz \
            "data.image_dir.train=$train_dirs" "init_ckpt=\"$ckpt\"" pl_seed="$d" \
            < /dev/null > "$QUEUE_DIR/$job.log" 2>&1
        rc=$?
        log_status "END   $job on GPU $GPU: exit $rc"
        if [ "$rc" -ne 0 ]; then
            log_status "NO SCORE $job (training failed)"
            return
        fi
    fi
    run=$(ls -td lightning_logs/*_np_${fold}_adapt_${fl}_a1${v}_d${d}_*_s${d} 2>/dev/null | head -1)
    if [ -z "$run" ]; then log_status "NO RUN DIR for $job"; return; fi
    # # test.py scores a last.ckpt when no final_*.ckpt exists; a failed run must not be recorded
    if ! ls "$run"/checkpoints/final_*.ckpt > /dev/null 2>&1; then
        log_status "NO SCORE $job (no final checkpoint)"
        return
    fi
    score "rest_$job" "${run##*/}" final "$year" "$fl" "$excl" np_rest
}

# # received scores are already one pass per flight and draw; they stay on the first GPU
read -r GPU _ <<<"$GPUS"
export CUDA_VISIBLE_DEVICES=$GPU
for d in $DRAWS; do
  while IFS=$'\t' read -r kind job fold fl year dd v tiles excl steps received train_dirs; do
    [ "$kind" = kind ] && continue
    [ "$dd" = "$d" ] || continue
    [ "$kind" = received ] || continue
    score "$job" "$received" best "$year" "$fl" "$excl" "np_rest_d$d"
  done < "$QUEUE_DIR/jobs.tsv"
done

: > "$PENDING"
while IFS= read -r line || [ -n "$line" ]; do
    IFS=$'\t' read -r kind job fold fl year dd v tiles excl steps received train_dirs <<<"$line"
    [ "$kind" = kind ] && continue
    case " $DRAWS " in *" $dd "*) ;; *) continue ;; esac
    [ "$kind" = ft ] || [ "$kind" = pc ] || continue
    case " $VARIANTS " in *" $v "*) ;; *) continue ;; esac
    if [ "$kind" = pc ]; then
        name="np_${fold}_adapt_${fl}_a1${v}_d${dd}"
        metrics="lightning_logs/pc_${name}/quantitative/metrics_semseg.json"
        if [ -f "$metrics" ]; then
            log_status "SKIP  $job (scored)"
            if ! grep -q "^$job " "$QUEUE_DIR/map.txt"; then
                append_map "$job pc_${name} quantitative/metrics_semseg.json"
            fi
            continue
        fi
    else
        if grep -q "Training finished" "$QUEUE_DIR/$job.log" 2>/dev/null \
            && grep -q "^rest_$job " "$QUEUE_DIR/map.txt"; then
            log_status "SKIP  $job (trained)"
            continue
        fi
    fi
    printf '%s\n' "$line" >> "$PENDING"
done < "$QUEUE_DIR/jobs.tsv"

npending=$(wc -l < "$PENDING" | tr -d ' ')
log_status "training jobs queued: $npending on GPUs $GPUS"

worker() {
    local GPU=$1 line
    export CUDA_VISIBLE_DEVICES=$GPU
    log_status "worker GPU $GPU ready"
    while true; do
        if [ ! -s "$PENDING" ]; then
            sleep 1
            [ -s "$PENDING" ] || return 0
        fi
        wait_for_gpu
        line=$(pop_job) || return 0
        [ -n "$line" ] || return 0
        IFS=$'\t' read -r kind job fold fl year dd v tiles excl steps received train_dirs <<<"$line"
        if [ "$kind" = pc ]; then
            run_pc "$kind" "$job" "$fold" "$fl" "$year" "$dd" "$v" "$tiles" "$excl" "$steps"
        else
            run_ft "$kind" "$job" "$fold" "$fl" "$year" "$dd" "$v" "$tiles" "$excl" "$steps" "$received" "$train_dirs"
        fi
    done
}

pids=()
for g in $GPUS; do
    worker "$g" &
    pids+=("$!")
done
fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
done
if [ "$fail" -ne 0 ]; then
    log_status "a worker exited with an error"
    exit 1
fi
log_status "queue finished"
