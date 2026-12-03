#!/usr/bin/env bash
# Queue of 3/4 Dec, task 2 final comparison: plain fine-tuning on EXACTLY the training sets
# of Lilly's PlantCLEF heads (adapt_cv3_novel_pcset), 8 table cells x her 3 draws = 24 runs.
# Per run: her head's train_tiles (results/fewshot/adapt/cv3_pc24_k10/<sp>_<flight>_k10_s<d>.json
# in her node worktree) are written to a tile list, her step count is used as max_steps, and
# pl_seed = draw. Each run ends with train.py's test pass on the other flights of the site,
# then is scored on the rest of its adapted flight (whole flight minus the task 1 cover
# train_tiles.txt), as every other task 2 arm.
#
#   tmux new -s pcset
#   AFTER=lightning_logs/queue_2026-12-03_novel_hardneg/status.txt GPU=1 \
#       bash scripts/queues/queue_2026-12-04_novel_pcset.sh
#
# AFTER: a queue status file to wait for ("queue finished") before the first job, so two
# training jobs never share the GPU. Rerunning resumes: trained runs (log with "Test
# metric") and scored runs (map.txt) are skipped. Logs, tile lists, status, map:
# lightning_logs/queue_2026-12-04_novel_pcset/. Report: reports/scripts/pcset_report.py.

# # ~/.bashrc (WANDB_API_KEY) and conda use unset variables: source them before set -u
source ~/.bashrc
source /zfs/ai4good/groups/neophytes/miniforge3/etc/profile.d/conda.sh
conda activate /zfs/ai4good/groups/neophytes/miniforge3/envs/ai4good-neophytes
set -u

GPU=${GPU:-1}
K=10
DRAWS=${DRAWS:-"1 2 3"}
AFTER=${AFTER:-}
MIN_FREE_GIB=${MIN_FREE_GIB:-36}
PC=/zfs/ai4good/groups/neophytes/zhixuan_li/ai4good-neophytes/results/fewshot/adapt/cv3_pc24_k10
export CUDA_VISIBLE_DEVICES=$GPU

cd "$(dirname "$0")/../.."
QUEUE_DIR=lightning_logs/queue_2026-12-04_novel_pcset
mkdir -p "$QUEUE_DIR/tiles"
touch "$QUEUE_DIR/map.txt"

log_status() { echo "$(date '+%F %T')  $*" | tee -a "$QUEUE_DIR/status.txt"; }

wait_for_gpu() {
    while true; do
        free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU" | tr -d ' ')
        if [ "$free_mib" -ge $((MIN_FREE_GIB * 1024)) ]; then return; fi
        echo "$(date '+%F %T')  GPU $GPU has $((free_mib / 1024)) GiB free, waiting for ${MIN_FREE_GIB} GiB ..."
        sleep 300
    done
}

if [ -n "$AFTER" ]; then
    log_status "waiting for $AFTER to finish"
    until grep -q "queue finished" "$AFTER" 2>/dev/null; do sleep 300; done
fi

declare -A YEAR=([Basel_2_3]=2024 [Rivera_1_1]=2025 [Waltenschwil_1_1]=2024 [Dornach_1_1]=2025)
declare -A NOVEL=([Basel_2_3]="A_altissima B_davidii S_inaequidens" [Rivera_1_1]="B_davidii"
                  [Waltenschwil_1_1]="R_japonica" [Dornach_1_1]="B_orientalis B_davidii A_altissima")
FLIGHTS="Rivera_1_1 Waltenschwil_1_1 Basel_2_3 Dornach_1_1"

# # the cv3 training folders (her source tiles come from these)
CV3_TRAIN=$(python -c "import yaml; print(','.join(\"'\" + d + \"'\" for d in yaml.safe_load(open('configs/data/split_cv3.yaml'))['image_dir']['train']))")

for d in $DRAWS; do
  for fl in $FLIGHTS; do
    t1=$(ls -td lightning_logs/*_np_cv3_adapt_${fl}_k${K}cover_tp05_steps500_*_s1 2>/dev/null | head -1)
    if [ -z "$t1" ]; then log_status "NO TASK 1 RUN for $fl"; continue; fi
    excl=$t1/train_tiles.txt
    fd=../data/Neophytes/${YEAR[$fl]}/$fl
    for sp in ${NOVEL[$fl]}; do
        job=pcset_${sp}_${fl}_d${d}
        head=$PC/${sp}_${fl}_k${K}_s${d}.json
        if [ ! -f "$head" ]; then log_status "NO PLANTCLEF HEAD $head"; continue; fi
        tiles=$QUEUE_DIR/tiles/${sp}_${fl}_d${d}.txt
        steps=$(python -c "import json; h = json.load(open('$head')); open('$tiles', 'w').write('\n'.join(h['train_tiles']) + '\n'); print(h['steps'])")
        if grep -q "Test metric" "$QUEUE_DIR/$job.log" 2>/dev/null; then
            log_status "SKIP  $job (trained)"
        else
            wait_for_gpu
            log_status "START $job ($(wc -l < "$tiles") tiles, $steps steps)"
            python train.py +experiment=adapt_cv3_novel_pcset data.novel_species="$sp" \
                data.adapt_year="${YEAR[$fl]}" data.adapt_flight="$fl" data.pc_draw="$d" \
                data.few_shot_tiles="$tiles" model.max_steps="$steps" \
                "data.image_dir.train=[$CV3_TRAIN,'$fd/train','$fd/test','$fd/val']" \
                data.train_transforms.0.params.targeted_prob=0.95 pl_seed="$d" \
                < /dev/null > "$QUEUE_DIR/$job.log" 2>&1
            log_status "END   $job: exit $?"
        fi
        run=$(ls -td lightning_logs/*_np_nv${sp}_adapt_${fl}_k${K}pcset_d${d}_*_s${d} 2>/dev/null | head -1)
        if [ -z "$run" ] || grep -q "^rest_$job " "$QUEUE_DIR/map.txt"; then continue; fi
        wait_for_gpu
        log_status "START rest_$job: ${run##*/}"
        python test.py +experiment=adapt_eval exp_name="${run##*/}" ckpt_type=final \
            data=neophytes_split_cv3_test data.data_name=np_cv3_rest \
            "data.image_dir.test=['$fd/train','$fd/test','$fd/val']" data.exclude_tiles="$excl" \
            < /dev/null > "$QUEUE_DIR/rest_$job.log" 2>&1
        rc=$?
        log_status "END   rest_$job: exit $rc"
        if [ $rc -eq 0 ]; then
            tdir=$(ls -td "$run"/test_*_np_cv3_rest_* 2>/dev/null | head -1)
            echo "rest_$job ${run##*/} ${tdir##*/}" >> "$QUEUE_DIR/map.txt"
        fi
    done
  done
done

log_status "queue finished"
