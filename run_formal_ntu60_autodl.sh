#!/usr/bin/env bash
set -euo pipefail

BASE=/root/autodl-tmp
PY="$BASE/venv-ctr-infer/bin/python"
RAW="$BASE/ntu60/nturgbd_raw/nturgb+d_skeletons"
TEST="$BASE/ctr-gcn/data/ntu/NTU60_CS.npz"
TRAIN="$BASE/ntu60/ntu/NTU60_CS_sgn_train_named.npz"
SHARED="$BASE/gcn-mamba-frame-occlusion.9PnZS5/seed2026"
HISTORICAL="$BASE/gcn-mamba-t20-b64.TdSJbU/best.pth"
RUN=$(cd -- "${1:?Usage: bash run_formal_ntu60_autodl.sh RUN_DIRECTORY [audit|formal]}" && pwd)
MODE=${2:-formal}
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-1}
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

[[ "$MODE" == audit || "$MODE" == formal ]] || { echo "Unknown mode $MODE" >&2; exit 2; }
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

if [[ "$MODE" == audit ]]; then
    [[ -r "$HISTORICAL" ]] || { echo "Missing historical checkpoint $HISTORICAL"; exit 1; }
    "$PY" -u evaluate_state_ablation.py "${EVAL[@]}" --allow-historical-weights --checkpoint "$HISTORICAL" \
        --mask-seeds 2026 --visible-origin --limit 32 --output "$RUN/smoke"
    "$PY" -u evaluate_state_ablation.py "${EVAL[@]}" --allow-historical-weights --checkpoint "$HISTORICAL" \
        --mask-seeds 2026 --output "$RUN/original-origin"
    "$PY" -u evaluate_state_ablation.py "${EVAL[@]}" --allow-historical-weights --checkpoint "$HISTORICAL" \
        --mask-seeds 2026 --visible-origin --output "$RUN/visible-origin"
    "$PY" -u report_formal_ntu60.py --runs "$RUN/visible-origin" --audit-before "$RUN/original-origin" \
        --output "$RUN/statistics"
else
    if [[ ! -e "$TRAIN" ]]; then
        "$PY" -u prepare_ntu60_cs.py --train-only --raw-dir "$RAW" --output "$TRAIN"
    fi
    TRAIN_SEEDS=(1337 1338 1339)
    for seed in "${TRAIN_SEEDS[@]}"; do
        mkdir "$RUN/train-$seed"
        "$PY" -u main_Mamba.py --train 1 --case 0 --seg 20 --subject-validation --batch-size 64 --max-epochs 160 \
            --workers 4 --lr 0.001 --weight-decay 0.0001 --seed "$seed" --network "$(basename "$RUN")-$seed" \
            --data-path "$TRAIN" --checkpoint "$RUN/train-$seed/best.pth" | tee "$RUN/train-$seed/train.log"
        grep -q "^SUBJECT_TRAIN_OK seed=$seed epochs=160 best_epoch=" "$RUN/train-$seed/train.log"
        [[ -s "$RUN/train-$seed/best.pth" && -s "$RUN/train-$seed/subject_split.npz" ]]
    done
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
if [[ "$MODE" == audit ]]; then [[ -s "$RUN/statistics/normalization_audit.csv" ]]; fi
echo "FORMAL_NTU60_OK mode=$MODE run=$RUN"
if [[ "$AUTO_SHUTDOWN" == 1 ]]; then
    echo "SHUTDOWN_REQUESTED $(date -Is) results=$RUN/statistics"
    sync
    /usr/bin/shutdown
fi
