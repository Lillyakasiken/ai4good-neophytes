#!/usr/bin/env bash
# Queue of 3 Dec: species adaption with flight-PU (adapt_cv3_novel_flightpu) on the 8 table
# cells of the earlier task 2 queues (cv3 held-out sites; R. japonica @ Dornach_1_1 is left
# out, 2 scored tiles). Same five-species bases, same 10 labelled tiles per cell, same
# scoring as before, so the numbers go into the same table:
#   * labelled tiles: the train_tiles.txt of the cell's run of 25 Nov
#     (queue_2026-11-25_novel_cover, branch fewshot-adaption), read from $FEWSHOT_LOGS;
#   * each run ends with train.py's test pass on the other flights of the site, then is
#     scored on the rest of its adapted flight: the whole flight minus the task 1 cover
#     tiles of that flight (their train_tiles.txt, also in $FEWSHOT_LOGS).
# ARMS are values of model.pu.alpha, one run per cell each: "auto" (the top share of the
# unlabelled pixels, estimated, is ignored) and "0" (every unlabelled pixel is background).
# Both run by default; ARMS=auto runs one.
#
#   tmux new -s flightpu
#   GPU=1 bash scripts/queues/queue_2026-12-03_novel_flightpu.sh
#
# Rerunning resumes: trained runs (log with "Test metric") and scored runs (map.txt) are
# skipped. Logs, status, map: lightning_logs/queue_2026-12-03_novel_flightpu/.

# # ~/.bashrc (WANDB_API_KEY) and conda use unset variables: source them before set -u
source ~/.bashrc
source /zfs/ai4good/groups/neophytes/miniforge3/etc/profile.d/conda.sh
conda activate /zfs/ai4good/groups/neophytes/miniforge3/envs/ai4good-neophytes
set -u

GPU=${GPU:-1}
K=${K:-10}
SEED=${SEED:-1}
MIN_FREE_GIB=${MIN_FREE_GIB:-36}
ARMS=${ARMS:-"auto 0"}
FEWSHOT_LOGS=${FEWSHOT_LOGS:-/zfs/ai4good/groups/neophytes/mzehnde/ai4good-neophytes-fewshot/lightning_logs}
export CUDA_VISIBLE_DEVICES=$GPU

cd "$(dirname "$0")/../.."
QUEUE_DIR=lightning_logs/queue_2026-12-03_novel_flightpu
mkdir -p "$QUEUE_DIR"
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

# # flight -> year; new species per flight (the 8 table cells). Small flights first, so the
# # first results arrive early.
declare -A YEAR=([Basel_2_3]=2024 [Rivera_1_1]=2025 [Waltenschwil_1_1]=2024 [Dornach_1_1]=2025)
declare -A NOVEL=([Basel_2_3]="B_davidii A_altissima S_inaequidens" [Rivera_1_1]="B_davidii"
                  [Waltenschwil_1_1]="R_japonica" [Dornach_1_1]="B_davidii A_altissima B_orientalis")
FLIGHTS=${FLIGHTS:-"Waltenschwil_1_1 Rivera_1_1 Basel_2_3 Dornach_1_1"}

for fl in $FLIGHTS; do
    # # tiles left out of the score: the task 1 cover tiles of the flight
    t1=$(ls -td "$FEWSHOT_LOGS"/*_np_cv3_adapt_${fl}_k${K}cover_tp05_steps500_*_s${SEED} 2>/dev/null | head -1)
    if [ -z "$t1" ]; then log_status "NO TASK 1 RUN for $fl"; continue; fi
    excluded=$t1/train_tiles.txt
    d=../data/Neophytes/${YEAR[$fl]}/$fl
    for sp in ${NOVEL[$fl]}; do
        # # the labelled tiles of the cell: exactly those of the 25 Nov run
        t2=$(ls -td "$FEWSHOT_LOGS"/*_np_nv${sp}_adapt_${fl}_k${K}list_tp05_hlr0.0005_dlr0.0005_steps500_*_s${SEED} 2>/dev/null | head -1)
        if [ -z "$t2" ]; then log_status "NO TILE LIST for $sp @ $fl"; continue; fi
        tiles=$t2/train_tiles.txt
        for arm in $ARMS; do
            job=flightpu_${sp}_${fl}_a${arm}
            if grep -q "Test metric" "$QUEUE_DIR/$job.log" 2>/dev/null; then
                log_status "SKIP  $job (trained)"
            else
                wait_for_gpu
                log_status "START $job"
                python train.py +experiment=adapt_cv3_novel_flightpu data.novel_species="$sp" \
                    data.adapt_year="${YEAR[$fl]}" data.adapt_flight="$fl" data.few_shot_k="$K" \
                    data.few_shot_tiles="$tiles" model.pu.alpha="$arm" \
                    pl_seed="$SEED" < /dev/null > "$QUEUE_DIR/$job.log" 2>&1
                log_status "END   $job: exit $?"
            fi
            run=$(ls -td lightning_logs/*_np_nv${sp}_adapt_${fl}_k${K}_flightpu_a${arm}_steps*_s${SEED} 2>/dev/null | head -1)
            if [ -z "$run" ] || grep -q "^rest_$job " "$QUEUE_DIR/map.txt"; then continue; fi
            wait_for_gpu
            log_status "START rest_$job: ${run##*/}"
            python test.py +experiment=adapt_eval exp_name="${run##*/}" ckpt_type=final \
                data=neophytes_split_cv3_test data.data_name=np_cv3_rest \
                "data.image_dir.test=['$d/train','$d/test','$d/val']" data.exclude_tiles="$excluded" \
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
