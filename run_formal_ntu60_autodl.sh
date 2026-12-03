#!/usr/bin/env bash
set -euo pipefail

BASE=/root/autodl-tmp
PY="$BASE/venv-ctr-infer/bin/python"
RAW="$BASE/ntu60/nturgbd_raw/nturgb+d_skeletons"
TEST="$BASE/ctr-gcn/data/ntu/NTU60_CS.npz"
TRAIN="$BASE/ntu60/ntu/NTU60_CS_sgn_train_named.npz"
TRAIN_IDS="$BASE/ntu60/ntu/CTR_NTU60_CS_verified_train_ids.npz"
SHARED="$BASE/gcn-mamba-frame-occlusion.9PnZS5/seed2026"
HISTORICAL="$BASE/gcn-mamba-t20-b64.TdSJbU/best.pth"
RUN=$(cd -- "${1:?Usage: bash run_formal_ntu60_autodl.sh RUN_DIRECTORY [audit|train-audit|formal]}" && pwd)
MODE=${2:-formal}
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-1}
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

[[ "$MODE" == audit || "$MODE" == train-audit || "$MODE" == formal ]] || { echo "Unknown mode $MODE" >&2; exit 2; }
[[ "$AUTO_SHUTDOWN" == 0 || "$AUTO_SHUTDOWN" == 1 ]] || exit 2
[[ ! -e "$RUN/run.log" ]] || { echo "Run directory already in use: $RUN" >&2; exit 1; }
exec >> "$RUN/run.log" 2>&1
trap 'rc=$?; if (( rc != 0 )); then echo "FAILED exit=$rc run=$RUN" >&2; fi' EXIT

[[ -x "$PY" && -d "$RAW" && -r "$TEST" ]] || { echo 'Missing Python, test NPZ or raw skeletons'; exit 1; }
if [[ "$AUTO_SHUTDOWN" == 1 && ! -x /usr/bin/shutdown ]]; then
    echo 'Missing /usr/bin/shutdown. Set AUTO_SHUTDOWN=0 to keep the instance running.' >&2
    exit 1
fi
for name in sampling.npz mask_manifest.csv summary.json; do
    [[ -s "$SHARED/$name" ]] || { echo "Missing shared protocol artifact $SHARED/$name"; exit 1; }
done
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd -- "$REPO"
echo "START $(date -Is) mode=$MODE run=$RUN"
git log -1 --oneline
printf '%s\n' "$$" > "$RUN/pid"
EVAL=(--data-path "$TEST" --raw-dir "$RAW" --shared-sampling "$SHARED" --profile interpolation-gate --batch-size 32)

audit_normalization() {
    local checkpoint=$1
    shift
    local options=("${EVAL[@]}" --checkpoint "$checkpoint" --mask-seeds 2026 "$@")
    echo "ORIGIN_AUDIT_START $(date -Is) checkpoint=$checkpoint"
    "$PY" -u evaluate_state_ablation.py "${options[@]}" --visible-origin --limit 32 --output "$RUN/smoke"
    "$PY" -u evaluate_state_ablation.py "${options[@]}" --output "$RUN/original-origin"
    "$PY" -u evaluate_state_ablation.py "${options[@]}" --visible-origin --output "$RUN/visible-origin"
    "$PY" -u report_formal_ntu60.py --runs "$RUN/visible-origin" --audit-before "$RUN/original-origin" \
        --output "$RUN/statistics"
    [[ -s "$RUN/statistics/normalization_audit.csv" ]]
}

train_subject_split() {
    local training_options
    if [[ -f "$TRAIN" ]]; then
        echo "TRAIN_DATA_REUSE $(date -Is) file=$TRAIN"
        training_options=(--data-path "$TRAIN")
    else
        if [[ ! -e "$TRAIN_IDS" ]]; then
            echo "TRAIN_ID_AUDIT_START $(date -Is) data=$TEST index=$TRAIN_IDS"
            "$PY" -u audit_ntu60_train_ids.py --data-path "$TEST" --raw-dir "$RAW" --output "$TRAIN_IDS"
        fi
        [[ -s "$TRAIN_IDS" ]]
        echo "TRAIN_ID_REUSE $(date -Is) data=$TEST index=$TRAIN_IDS"
        training_options=(--data-path "$TEST" --train-id-manifest "$TRAIN_IDS")
    fi
    local seed train_dir
    for seed in "$@"; do
        train_dir="$RUN/train-$seed"
        mkdir "$train_dir"
        echo "SUBJECT_TRAIN_START $(date -Is) seed=$seed output=$train_dir"
        "$PY" -u main_Mamba.py --train 1 --case 0 --seg 20 --subject-validation --batch-size 64 --max-epochs 160 \
            --workers 4 --lr 0.001 --weight-decay 0.0001 --seed "$seed" --output-dir "$train_dir" \
            "${training_options[@]}" --checkpoint "$train_dir/best.pth" |& tee "$train_dir/train.log"
        grep -Eq "^SUBJECT_TRAIN_OK seed=$seed epochs=160 best_epoch=[1-9][0-9]*$" "$train_dir/train.log"
        [[ -s "$train_dir/best.pth" && -s "$train_dir/subject_split.npz" ]]
    done
}

if [[ "$MODE" == audit ]]; then
    [[ -r "$HISTORICAL" ]] || { echo "Missing historical checkpoint $HISTORICAL"; exit 1; }
    audit_normalization "$HISTORICAL" --allow-historical-weights
elif [[ "$MODE" == train-audit ]]; then
    train_subject_split 1337
    audit_normalization "$RUN/train-1337/best.pth"
else
    TRAIN_SEEDS=(1337 1338 1339)
    train_subject_split "${TRAIN_SEEDS[@]}"
    "$PY" -u evaluate_state_ablation.py "${EVAL[@]}" --checkpoint "$RUN/train-1337/best.pth" \
        --mask-seeds 2026 --visible-origin --limit 32 --output "$RUN/smoke"
    RESULTS=()
    for seed in "${TRAIN_SEEDS[@]}"; do
        RESULTS+=("$RUN/test-$seed")
        "$PY" -u evaluate_state_ablation.py "${EVAL[@]}" --checkpoint "$RUN/train-$seed/best.pth" \
            --mask-seeds 2026 2027 2028 --visible-origin --output "$RUN/test-$seed"
    done
    "$PY" -u report_formal_ntu60.py --runs "${RESULTS[@]}" --output "$RUN/statistics"
fi

[[ -s "$RUN/statistics/paired_summary.json" && -s "$RUN/statistics/paired_by_condition.csv" ]]
echo "FORMAL_NTU60_OK mode=$MODE run=$RUN"
if [[ "$AUTO_SHUTDOWN" == 1 ]]; then
    echo "SHUTDOWN_REQUESTED $(date -Is) results=$RUN/statistics"
    sync
    /usr/bin/shutdown
fi
