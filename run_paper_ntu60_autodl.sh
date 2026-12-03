#!/usr/bin/env bash
set -euo pipefail

BASE=/root/autodl-tmp
PY=${GCN_MAMBA_PYTHON:-"$BASE/venv-ctr-infer/bin/python"}
RAW=${NTU60_RAW_DIR:-"$BASE/ntu60/nturgbd_raw/nturgb+d_skeletons"}
SAMPLING=${NTU60_SHARED_PROTOCOL:-"$BASE/gcn-mamba-frame-occlusion.9PnZS5/seed2026"}
RUN=$(cd -- "${1:?Usage: bash run_paper_ntu60_autodl.sh RUN_DIRECTORY TRAIN_AUDIT_DIRECTORY}" && pwd)
PRIOR=$(cd -- "${2:?Supply the completed train-audit directory}" && pwd)
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-1}
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

[[ ! -e "$RUN/run.log" ]] || { echo "Run directory already in use: $RUN" >&2; exit 1; }
exec >> "$RUN/run.log" 2>&1
trap 'rc=$?; if (( rc != 0 )); then echo "PAPER_FAILED exit=$rc run=$RUN" >&2; fi' EXIT
[[ "$AUTO_SHUTDOWN" == 0 || "$AUTO_SHUTDOWN" == 1 ]] || exit 2
[[ -x "$PY" && -d "$RAW" ]] || { echo "Missing Python or raw skeleton directory: $PY $RAW" >&2; exit 1; }
if [[ "$AUTO_SHUTDOWN" == 1 && ! -x /usr/bin/shutdown ]]; then
    echo 'Missing /usr/bin/shutdown. Set AUTO_SHUTDOWN=0 to keep the instance running.' >&2
    exit 1
fi
for file in "$PRIOR/train-1337/best.pth" "$PRIOR/train-1337/subject_split.npz" "$PRIOR/visible-origin/summary.json" \
            "$SAMPLING/sampling.npz" "$SAMPLING/summary.json" "$SAMPLING/mask_manifest.csv"; do
    [[ -s "$file" ]] || { echo "Missing experiment artifact: $file" >&2; exit 1; }
done

export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd -- "$REPO"
printf '%s\n' "$$" > "$RUN/pid"
echo "PAPER_START $(date -Is) run=$RUN prior=$PRIOR"
git log -1 --oneline
"$PY" -u calibrate_paper_ntu60.py --prior "$PRIOR" --raw-dir "$RAW" --shared-sampling "$SAMPLING" \
    --output "$RUN/results" --batch-size 32
grep -q '^PAPER_NTU60_OK seed=2029 samples=16487 ' "$RUN/run.log"
for file in locked_config.json validation_scores.csv validation_sampling.npz paper_results.md test_audit.json test_predictions.csv \
            test_comparison.csv test_paired_long_gap.csv validation_mask_manifest.csv mask_manifest.csv; do
    [[ -s "$RUN/results/$file" ]] || { echo "Missing paper result: $file" >&2; exit 1; }
done
if [[ "$AUTO_SHUTDOWN" == 1 ]]; then
    echo "SHUTDOWN_REQUESTED $(date -Is) results=$RUN/results"
    sync
    /usr/bin/shutdown
fi
