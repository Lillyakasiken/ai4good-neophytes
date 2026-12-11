#!/usr/bin/env bash
# Task 2 final tables, A1 (fine-tuning ablation; splits/task2/README.md): 12 cells x 3 draws
# x 4 variants (k10, bg, bgknown, frz) = 144 fine-tuning runs on exactly the listed tiles (adapt_novel_a1), each scored on the rest of its adapted
# flight (whole flight minus the draw's cover tiles); plus the received model of the
# site's fold on the same tiles, per flight and draw (24 passes). Draw by draw, so that
# finished draws are complete when the queue is stopped.
#
#   tmux new -s a1
#   GPU=1 bash scripts/queues/queue_2026-12-06_task2_a1.sh
#
# Env: GPU (default 1); AFTER = a queue status file to wait for ("queue finished");
# DRAWS (default "1 2 3"); VARIANTS (default "k10 bg bgknown frz"). Rerunning resumes:
# trained runs (log with "Training finished") and scored jobs (map.txt) are skipped.
# Logs, tile lists, status, map: lightning_logs/queue_2026-12-06_task2_a1/.

# # ~/.bashrc (WANDB_API_KEY) and conda use unset variables: source them before set -u
source ~/.bashrc
source /zfs/ai4good/groups/neophytes/miniforge3/etc/profile.d/conda.sh
conda activate /zfs/ai4good/groups/neophytes/miniforge3/envs/ai4good-neophytes
set -u

GPU=${GPU:-1}
DRAWS=${DRAWS:-"1 2 3"}
VARIANTS=${VARIANTS:-"k10 bg bgknown frz"}
AFTER=${AFTER:-}
MIN_FREE_GIB=${MIN_FREE_GIB:-36}
export CUDA_VISIBLE_DEVICES=$GPU

cd "$(dirname "$0")/../.."
QUEUE_DIR=lightning_logs/queue_2026-12-06_task2_a1
mkdir -p "$QUEUE_DIR"
touch "$QUEUE_DIR/map.txt"

log_status() { echo "$(date '+%F %T')  $*" | tee -a "$QUEUE_DIR/status.txt"; }

wait_for_gpu() {
    while true; do
        free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" < /dev/null | tr -d ' ')
        if [ "$free_mib" -ge $((MIN_FREE_GIB * 1024)) ]; then return; fi
        echo "$(date '+%F %T')  GPU $GPU has $((free_mib / 1024)) GiB free, waiting for ${MIN_FREE_GIB} GiB ..."
        sleep 300
    done
}

if [ -n "$AFTER" ]; then
    log_status "waiting for $AFTER to finish"
    until grep -q "queue finished" "$AFTER" 2>/dev/null; do sleep 300; done
fi

# # the received models (one per course fold, seed 42) live in other worktrees' lightning_logs:
# # copy their checkpoints here, so that test.py finds them and writes its scores into this worktree
G=/zfs/ai4good/groups/neophytes
for run in $(python -c "from scripts.task2_a1_jobs import RECEIVED; print(' '.join(RECEIVED.values()))"); do
    if ls lightning_logs/"$run"/checkpoints/best_epoch=*.ckpt > /dev/null 2>&1; then continue; fi
    src=$(ls -d "$G/lightning_logs/$run" "$G/mzehnde/ai4good-neophytes-fewshot/lightning_logs/$run" 2>/dev/null | head -1)
    if [ -z "$src" ]; then log_status "NO RECEIVED RUN $run"; exit 1; fi
    mkdir -p lightning_logs/"$run"/checkpoints
    cp "$src"/checkpoints/best_epoch=*.ckpt lightning_logs/"$run"/checkpoints/
done

python scripts/task2_a1_jobs.py --out "$QUEUE_DIR" || { log_status "job list failed"; exit 1; }

score() {   # $1 job name, $2 run dir name, $3 ckpt_type, $4 year, $5 flight, $6 excluded tiles, $7 data_name
    local fd=../data/Neophytes/$4/$5
    if grep -q "^$1 " "$QUEUE_DIR/map.txt"; then return; fi
    wait_for_gpu
    log_status "START $1: $2"
    python test.py +experiment=adapt_eval exp_name="$2" ckpt_type="$3" \
        data=neophytes_split_cv3_test data.data_name="$7" \
        "data.image_dir.test=['$fd/train','$fd/test','$fd/val']" data.exclude_tiles="$6" \
        < /dev/null > "$QUEUE_DIR/$1.log" 2>&1
    local rc=$?
    log_status "END   $1: exit $rc"
    if [ $rc -eq 0 ]; then
        local tdir
        tdir=$(ls -td lightning_logs/"$2"/test_*_"$7"_* 2>/dev/null | head -1)
        echo "$1 $2 ${tdir##*/}" >> "$QUEUE_DIR/map.txt"
    fi
}

for d in $DRAWS; do
  while IFS=$'\t' read -r kind job sp fl year dd v tiles excl steps received train_dirs; do
    [ "$kind" = kind ] && continue
    [ "$dd" = "$d" ] || continue
    if [ "$kind" = received ]; then
        score "$job" "$received" best "$year" "$fl" "$excl" "np_rest_d$d"
        continue
    fi
    case " $VARIANTS " in *" $v "*) ;; *) continue ;; esac
    if grep -q "Training finished" "$QUEUE_DIR/$job.log" 2>/dev/null; then
        log_status "SKIP  $job (trained)"
    else
        frz=false; [ "$v" = frz ] && frz=true
        wait_for_gpu
        log_status "START $job ($(wc -l < "$tiles") tiles, $steps steps)"
        python train.py +experiment=adapt_novel_a1 data.novel_species="$sp" \
            data.adapt_flight="$fl" data.a1_variant="$v" data.a1_draw="$d" \
            data.few_shot_tiles="$tiles" model.max_steps="$steps" model.freeze_encoder=$frz \
            "data.image_dir.train=$train_dirs" pl_seed="$d" \
            < /dev/null > "$QUEUE_DIR/$job.log" 2>&1
        log_status "END   $job: exit $?"
    fi
    run=$(ls -td lightning_logs/*_np_nv${sp}_adapt_${fl}_a1${v}_d${d}_*_s${d} 2>/dev/null | head -1)
    if [ -z "$run" ]; then log_status "NO RUN DIR for $job"; continue; fi
    score "rest_$job" "${run##*/}" final "$year" "$fl" "$excl" np_rest
  done < "$QUEUE_DIR/jobs.tsv"
done

log_status "queue finished"
