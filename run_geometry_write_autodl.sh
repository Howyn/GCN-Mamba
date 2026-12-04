#!/usr/bin/env bash
set -euo pipefail

BASE=/root/autodl-tmp
PY=${GCN_MAMBA_PYTHON:-"$BASE/venv-ctr-infer/bin/python"}
RAW=${NTU60_RAW_DIR:-"$BASE/ntu60/nturgbd_raw/nturgb+d_skeletons"}
SAMPLING=${NTU60_SHARED_PROTOCOL:-"$BASE/gcn-mamba-frame-occlusion.9PnZS5/seed2026"}
RUN=$(cd -- "${1:?Usage: bash run_geometry_write_autodl.sh RUN_DIR TRAIN_AUDIT_DIR PAPER_RESULTS_DIR}" && pwd)
PRIOR=$(cd -- "${2:?Supply the train-audit directory}" && pwd)
PAPER=$(cd -- "${3:?Supply the paper results directory}" && pwd)
AUTO_SHUTDOWN=${AUTO_SHUTDOWN:-1}
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

[[ ! -e "$RUN/run.log" ]] || { echo "Run directory already in use: $RUN" >&2; exit 1; }
exec >> "$RUN/run.log" 2>&1
trap 'rc=$?; if (( rc != 0 )); then echo "GEOMETRY_WRITE_FAILED exit=$rc run=$RUN" >&2; fi' EXIT
[[ "$AUTO_SHUTDOWN" == 0 || "$AUTO_SHUTDOWN" == 1 ]] || exit 2
[[ -x "$PY" ]] || { echo "Missing Python: $PY" >&2; exit 1; }
[[ -d "$RAW" ]] || { echo "Missing raw skeletons: $RAW" >&2; exit 1; }
if [[ "$AUTO_SHUTDOWN" == 1 && ! -x /usr/bin/shutdown ]]; then
    echo 'Missing /usr/bin/shutdown. Set AUTO_SHUTDOWN=0 to keep the instance running.' >&2
    exit 1
fi
for file in "$PRIOR/run.log" "$PRIOR/train-1337/best.pth" "$PRIOR/train-1337/subject_split.npz" \
            "$PRIOR/visible-origin/summary.json" "$PAPER/locked_config.json" "$PAPER/test_audit.json" \
            "$SAMPLING/sampling.npz" "$SAMPLING/summary.json" "$SAMPLING/mask_manifest.csv"; do
    [[ -s "$file" ]] || { echo "Missing experiment artifact: $file" >&2; exit 1; }
done

# Repeat the successful run's data source to preserve its input order and preprocessing.
source_line=$(grep -E '^TRAIN_(DATA_REUSE|FROM_RAW_IN_MEMORY|ID_REUSE) ' "$PRIOR/run.log" | tail -n 1 || true)
case "$source_line" in
    TRAIN_DATA_REUSE*)
        train_npz=${source_line#* file=}
        [[ -s "$train_npz" ]] || { echo "Missing prior training NPZ: $train_npz" >&2; exit 1; }
        training=(--data-path "$train_npz")
        ;;
    TRAIN_FROM_RAW_IN_MEMORY*) training=(--raw-train-dir "$RAW") ;;
    TRAIN_ID_REUSE*)
        paths=${source_line#* data=}
        train_npz=${paths% index=*}
        train_ids=${paths##* index=}
        [[ -s "$train_npz" && -s "$train_ids" ]] || { echo "Missing prior NPZ or ID manifest: $paths" >&2; exit 1; }
        training=(--data-path "$train_npz" --train-id-manifest "$train_ids")
        ;;
    *) echo "Training data source is absent from $PRIOR/run.log" >&2; exit 1 ;;
esac

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd -- "$REPO"
printf '%s\n' "$$" > "$RUN/pid"
echo "GEOMETRY_WRITE_START $(date -Is) run=$RUN"
git log -1 --oneline
sha256sum geometry_write.py main_Mamba.py model_Mamba.py evaluate_geometry_write.py
echo "$source_line"
"$PY" - "$PRIOR" "$PAPER" "$SAMPLING" <<'PY'
import json
import sys
from pathlib import Path
from evaluate_frame_occlusion import sha256

prior, paper, sampling = map(Path, sys.argv[1:])
locked = json.loads((paper / 'locked_config.json').read_text())
audit = json.loads((paper / 'test_audit.json').read_text())
origin = json.loads((prior / 'visible-origin/summary.json').read_text())
if (not origin['independent_validation'] or origin['normalization'] != 'visible_origin'
        or locked['test_mask_seed'] != 2029
        or sha256(prior / 'train-1337/best.pth') != locked['checkpoint_sha256']
        or origin['checkpoint_sha256'] != locked['checkpoint_sha256']
        or sha256(sampling / 'sampling.npz') != audit['test_sampling_sha256']):
    sys.exit('The baseline checkpoint or sampling disagrees with the locked paper experiment')
PY
"$PY" -u evaluate_geometry_write.py --smoke
grep -q '^GEOMETRY_CUDA_SMOKE_OK ' "$RUN/run.log"
TRAIN="$RUN/train-1337"
mkdir "$TRAIN"
"$PY" -u main_Mamba.py --train 1 --case 0 --seg 20 --subject-validation --geometry-write --batch-size 64 \
    --max-epochs 160 --workers 4 --lr 0.001 --weight-decay 0.0001 --seed 1337 --output-dir "$TRAIN" \
    --checkpoint "$TRAIN/best.pth" "${training[@]}" |& tee "$TRAIN/train.log"
grep -Eq '^SUBJECT_TRAIN_OK seed=1337 epochs=160 best_epoch=[1-9][0-9]*$' "$TRAIN/train.log"
"$PY" - "$PRIOR/train-1337/subject_split.npz" "$TRAIN/subject_split.npz" <<'PY'
import sys
import numpy as np

with np.load(sys.argv[1], allow_pickle=False) as old, np.load(sys.argv[2], allow_pickle=False) as new:
    if not all(np.array_equal(old[key], new[key]) for key in ('train_ids', 'val_ids', 'val_subjects', 'seed')):
        sys.exit('The clean training and held-out validation splits differ from the paper run')
PY
"$PY" -u evaluate_geometry_write.py --prior "$PRIOR" --paper-results "$PAPER" --shared-sampling "$SAMPLING" \
    --raw-dir "$RAW" --checkpoint "$TRAIN/best.pth" --output "$RUN/results" --batch-size 32
grep -q '^GEOMETRY_WRITE_OK seed=2029 samples=16487 ' "$RUN/run.log"
for file in geometry_write_results.md test_comparison.csv test_paired.csv test_predictions.csv write_strengths.csv \
            test_audit.json mask_manifest.csv; do
    [[ -s "$RUN/results/$file" ]] || { echo "Missing result: $file" >&2; exit 1; }
done
if [[ "$AUTO_SHUTDOWN" == 1 ]]; then
    echo "SHUTDOWN_REQUESTED $(date -Is) results=$RUN/results"
    sync
    /usr/bin/shutdown
fi
