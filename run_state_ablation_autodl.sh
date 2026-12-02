#!/usr/bin/env bash
set -euo pipefail

BASE=/root/autodl-tmp
PY="$BASE/venv-ctr-infer/bin/python"
NPZ="$BASE/ctr-gcn/data/ntu/NTU60_CS.npz"
RAW="$BASE/ntu60/nturgbd_raw/nturgb+d_skeletons"
WEIGHT="$BASE/gcn-mamba-t20-b64.TdSJbU/best.pth"
REFERENCE=${2:-"$BASE/gcn-mamba-frame-occlusion.9PnZS5/seed2026"}
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RUN=$(cd -- "${1:?Usage: bash run_state_ablation_autodl.sh RUN_DIRECTORY [BASELINE_DIRECTORY]}" && pwd)
LOG="$RUN/run.log"

if [[ -e "$LOG" || -e "$RUN/results" || -e "$RUN/smoke" ]]; then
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
echo "START $(date -Is) run=$RUN"
git log -1 --oneline
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OPTIONS=(--data-path "$NPZ" --raw-dir "$RAW" --checkpoint "$WEIGHT" --reference "$REFERENCE"
         --batch-size 32 --mask-seed 2026 --decay-per-raw-frame 0.05)

"$PY" -u evaluate_state_ablation.py "${OPTIONS[@]}" --output "$RUN/smoke" --limit 32
"$PY" -u evaluate_state_ablation.py "${OPTIONS[@]}" --output "$RUN/results"

grep -q '^ABLATION_OK samples=16487 conditions=6 methods=5 ' "$LOG"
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
