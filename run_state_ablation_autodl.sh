#!/usr/bin/env bash
set -euo pipefail

BASE=/root/autodl-tmp
PY="$BASE/venv-ctr-infer/bin/python"
NPZ="$BASE/ctr-gcn/data/ntu/NTU60_CS.npz"
RAW="$BASE/ntu60/nturgbd_raw/nturgb+d_skeletons"
WEIGHT="$BASE/gcn-mamba-t20-b64.TdSJbU/best.pth"
REFERENCE=${2:-"$BASE/gcn-mamba-frame-occlusion.9PnZS5/seed2026"}
MODE=${3:-original}
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RUN=$(cd -- "${1:?Usage: bash run_state_ablation_autodl.sh RUN_DIRECTORY [BASELINE_DIRECTORY] [MODE]}" && pwd)
LOG="$RUN/run.log"

case "$MODE" in
  original) PROFILE=original; METHODS=5; SEEDS=(2026) ;;
  explore) PROFILE=freeze-motion; METHODS=4; SEEDS=(2026) ;;
  confirm) PROFILE=freeze-motion; METHODS=4; SEEDS=(2027 2028) ;;
  interpolation) PROFILE=interpolation; METHODS=3; SEEDS=(2026) ;;
  interpolation-gate) PROFILE=interpolation-gate; METHODS=4; SEEDS=(2026) ;;
  *) echo "Unknown mode: $MODE" >&2; exit 2 ;;
esac
CONDITIONS=$((1 + 5 * ${#SEEDS[@]}))

if [[ -e "$LOG" || -e "$RUN/results" || -e "$RUN/smoke" || -e "$RUN/reference" ]]; then
    echo "Run directory is already in use: $RUN" >&2
    exit 1
fi
exec >> "$LOG" 2>&1
trap 'rc=$?; if (( rc != 0 )); then echo "FAILED exit=$rc. See $LOG." >&2; fi' EXIT

[[ -x "$PY" && -x /usr/bin/shutdown && -d "$RAW" && -r "$NPZ" && -r "$WEIGHT" ]] || {
    echo 'Missing AutoDL Python, shutdown command, raw skeletons, NPZ, or checkpoint.' >&2
    exit 1
}
for file in sampling.npz mask_manifest.csv summary.json predictions.csv; do
    if [[ ! -s "$REFERENCE/$file" ]]; then
        echo "Missing baseline artifact: $REFERENCE/$file" >&2
        exit 1
    fi
done

cd -- "$REPO"
printf '%s\n' "$$" > "$RUN/pid"
echo "START $(date -Is) run=$RUN mode=$MODE seeds=${SEEDS[*]}"
git log -1 --oneline
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
DATA=(--data-path "$NPZ" --checkpoint "$WEIGHT" --batch-size 32)
OPTIONS=("${DATA[@]}" --raw-dir "$RAW" --profile "$PROFILE")

"$PY" -u evaluate_state_ablation.py "${OPTIONS[@]}" --reference "$REFERENCE" --mask-seeds 2026 \
  --output "$RUN/smoke" --limit 32
if [[ "$MODE" == confirm ]]; then
    SAMPLING_SEED=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["sampling_seed"])' \
      "$REFERENCE/summary.json")
    echo "REFERENCE_START $(date -Is) seeds=${SEEDS[*]}"
    "$PY" -u evaluate_frame_occlusion.py "${DATA[@]}" --sampling "$REFERENCE/sampling.npz" \
      --sampling-seed "$SAMPLING_SEED" --mask-seeds "${SEEDS[@]}" --output "$RUN/reference"
    REFERENCE="$RUN/reference"
fi
"$PY" -u evaluate_state_ablation.py "${OPTIONS[@]}" --reference "$REFERENCE" --mask-seeds "${SEEDS[@]}" \
  --output "$RUN/results"

grep -q "^ABLATION_OK samples=16487 conditions=$CONDITIONS methods=$METHODS " "$LOG"
for file in metrics.csv comparison.csv comparison.md summary.json predictions.csv sampled_tracks.npz; do
    if [[ ! -s "$RUN/results/$file" ]]; then
        echo "Missing result: $RUN/results/$file" >&2
        exit 1
    fi
done
cat "$RUN/results/comparison.md"
echo "SHUTDOWN_REQUESTED $(date -Is) results=$RUN/results"
sync
/usr/bin/shutdown
