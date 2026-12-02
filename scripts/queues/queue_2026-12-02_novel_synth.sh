#!/usr/bin/env bash
# Queue of 2 Dec, task 2 with synthesis (adapt_cv3_novel_cover_synth) on the 9 cv3 cells of
# queue_2026-11-25_novel_cover (same base, tiles, lr 5e-4 head + decoder, 500 steps):
#   1. scripts/match_backgrounds.py per flight: source windows matched to the flight's windows
#   2. per cell two arms: real + background (p_paste 0, p_bg 0.25) and real + paste + background
#      (0.25 / 0.25); each run ends with train.py's test pass on the other flights of the site
#   3. each run scored on the rest of its adapted flight (whole flight minus the task 1 cover
#      train_tiles.txt), as queue_2026-11-26_restflight; recorded in map.txt
# The no-synthesis arm exists (25 Nov runs, rest of flight scored 26 Nov).
#
#   tmux new -s synth
#   GPU=1 bash scripts/queues/queue_2026-12-02_novel_synth.sh
#
# Rerunning resumes: matched CSVs, trained runs (log with "Test metric") and scored runs
# (map.txt) are skipped. Logs, status, map: lightning_logs/queue_2026-12-02_novel_synth/.

# # ~/.bashrc (WANDB_API_KEY) and conda use unset variables: source them before set -u
source ~/.bashrc
source /zfs/ai4good/groups/neophytes/miniforge3/etc/profile.d/conda.sh
conda activate /zfs/ai4good/groups/neophytes/miniforge3/envs/ai4good-neophytes
set -u

GPU=${GPU:-1}
K=${K:-10}
SEED=${SEED:-1}
MIN_FREE_GIB=${MIN_FREE_GIB:-36}
POOL=${POOL:-../ai4good-neophytes-synthesis/results/background_pool}
ARMS=${ARMS:-"0:0.25 0.25:0.25"}   # p_paste:p_bg
export CUDA_VISIBLE_DEVICES=$GPU
M=/zfs/ai4good/groups/neophytes/mzehnde
export HF_HOME=$M/cache/huggingface TORCH_HOME=$M/cache/torch   # cached DINOv2 weights

cd "$(dirname "$0")/../.."
QUEUE_DIR=lightning_logs/queue_2026-12-02_novel_synth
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

# # flight -> year; new species per flight (the 9 cells)
declare -A YEAR=([Basel_2_3]=2024 [Rivera_1_1]=2025 [Waltenschwil_1_1]=2024 [Dornach_1_1]=2025)
declare -A NOVEL=([Basel_2_3]="A_altissima B_davidii S_inaequidens" [Rivera_1_1]="B_davidii"
                  [Waltenschwil_1_1]="R_japonica" [Dornach_1_1]="B_orientalis B_davidii R_japonica A_altissima")
FLIGHTS="Basel_2_3 Rivera_1_1 Waltenschwil_1_1 Dornach_1_1"

# %% 1. matched backgrounds
for fl in $FLIGHTS; do
    missing=0
    for sp in ${NOVEL[$fl]}; do [ -f "results/matched_bg/${sp}_${fl}.csv" ] || missing=1; done
    if [ $missing -eq 0 ]; then log_status "SKIP  match_$fl (done)"; continue; fi
    wait_for_gpu
    log_status "START match_$fl"
    python scripts/match_backgrounds.py --flight "${YEAR[$fl]}/$fl" --species ${NOVEL[$fl]} --pool "$POOL" \
        < /dev/null > "$QUEUE_DIR/match_$fl.log" 2>&1
    log_status "END   match_$fl: exit $?"
done

# %% 2. + 3. per cell and arm: train, then score the rest of the flight
for fl in $FLIGHTS; do
    t1=$(ls -td lightning_logs/*_np_cv3_adapt_${fl}_k${K}cover_tp05_steps500_*_s${SEED} 2>/dev/null | head -1)
    if [ -z "$t1" ]; then log_status "NO TASK 1 RUN for $fl"; continue; fi
    tiles=$t1/train_tiles.txt
    d=../data/Neophytes/${YEAR[$fl]}/$fl
    for sp in ${NOVEL[$fl]}; do
        for arm in $ARMS; do
            pp=${arm%%:*} pb=${arm#*:}
            job=synth_${sp}_${fl}_p${pp}_b${pb}
            if grep -q "Test metric" "$QUEUE_DIR/$job.log" 2>/dev/null; then
                log_status "SKIP  $job (trained)"
            else
                wait_for_gpu
                log_status "START $job"
                python train.py +experiment=adapt_cv3_novel_cover_synth data.novel_species="$sp" \
                    data.adapt_year="${YEAR[$fl]}" data.adapt_flight="$fl" data.few_shot_k="$K" \
                    data.few_shot_tiles="$tiles" data.synthesis.p_paste="$pp" data.synthesis.p_bg="$pb" \
                    pl_seed="$SEED" < /dev/null > "$QUEUE_DIR/$job.log" 2>&1
                log_status "END   $job: exit $?"
            fi
            run=$(ls -td lightning_logs/*_np_nv${sp}_adapt_${fl}_k${K}list_syn${pp}bg${pb}_tp05_*_s${SEED} 2>/dev/null | head -1)
            if [ -z "$run" ] || grep -q "^rest_$job " "$QUEUE_DIR/map.txt"; then continue; fi
            wait_for_gpu
            log_status "START rest_$job: ${run##*/}"
            python test.py +experiment=adapt_eval exp_name="${run##*/}" ckpt_type=final \
                data=neophytes_split_cv3_test data.data_name=np_cv3_rest \
                "data.image_dir.test=['$d/train','$d/test','$d/val']" data.exclude_tiles="$tiles" \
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
