#!/usr/bin/env bash
set -euo pipefail

BASE=/root/autodl-tmp
PY="$BASE/venv-ctr-infer/bin/python"
NPZ="$BASE/ctr-gcn/data/ntu/NTU60_CS.npz"
REPO=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
RUN=$(cd -- "${1:?Usage: bash train_ntu60_autodl.sh RUN_DIRECTORY}" && pwd)
TAG=$(basename -- "$RUN")
RESULTS="$REPO/results/NTU/$TAG"
LOG="$RUN/train.log"

if [[ -e "$LOG" || -e "$RUN/best.pth" || -e "$RESULTS" ]]; then
    echo "Run directory is already in use: $RUN" >&2
    exit 1
fi
exec >> "$LOG" 2>&1
trap 'rc=$?; if (( rc != 0 )); then echo "FAILED exit=$rc. See $LOG." >&2; fi' EXIT

[[ -x "$PY" && -r "$NPZ" && -x /usr/bin/shutdown ]] || {
    echo 'Missing AutoDL Python, audited NPZ, or executable /usr/bin/shutdown.' >&2
    exit 1
}
printf '%s\n' "$$" > "$RUN/pid"
ln -s -- "$RESULTS" "$RUN/results"
cd -- "$REPO"
echo "START $(date -Is) run=$RUN"
git log -1 --oneline
export CUDA_VISIBLE_DEVICES=0 NVIDIA_TF32_OVERRIDE=0

"$PY" -u main_Mamba.py --train 1 --case 0 --seg 20 \
    --batch-size 64 --max-epochs 160 --workers 4 \
    --lr 0.001 --weight-decay 0.0001 --seed 1337 \
    --test-batch-size 32 --network "$TAG" \
    --data-path "$NPZ" --checkpoint "$RUN/best.pth"

if ! grep -Eq '^Epoch-160[[:space:]]+[0-9.]+s[[:space:]]' "$LOG" ||
   ! grep -Eq '^Test: accuracy [0-9.]+, clips: 16487, time:' "$LOG"; then
    echo 'Final epoch or full-test summary missing.' >&2
    exit 1
fi
for artifact in "$RUN/best.pth" "$RESULTS/0_log.csv" "$RESULTS/0_lable.txt" "$RESULTS/0_pred.txt"; do
    if [[ ! -s "$artifact" ]]; then
        echo "Missing or empty result: $artifact" >&2
        exit 1
    fi
done
grep -E '^Best val_acc:|^Test: accuracy ' "$LOG" > "$RUN/summary.txt"
echo "SHUTDOWN_REQUESTED $(date -Is) summary=$RUN/summary.txt"
sync
/usr/bin/shutdown
