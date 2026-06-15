Exit code: 0
Wall time: 0.2 seconds
Output:
#!/usr/bin/env bash
set -euo pipefail

RUNS="${RUNS:-1}"
EPOCHS="${EPOCHS:-3000}"
EVAL_EVERY="${EVAL_EVERY:-100}"
GPUS="${GPUS:-4}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LOG_DIR="$ROOT/full_reproduction/launcher_logs"
mkdir -p "$LOG_DIR"

jobs=()
for run in $(seq 1 "$RUNS"); do
  for mode in Vocalized Mimed Imagined; do
    for data in Word Sentence; do
      for fold in $(seq 1 6); do
        jobs+=("$mode $data $fold $run")
      done
    done
  done
done

run_gpu_queue() {
  local gpu="$1"
  local index="$gpu"
  while (( index < ${#jobs[@]} )); do
    read -r mode data fold run <<< "${jobs[$index]}"
    name="${mode}_${data}_run${run}_fold${fold}"
    echo "[$(date)] GPU $gpu starting $name"
    CUDA_VISIBLE_DEVICES="$gpu" python "$ROOT/repro/full_train.py" \
      --mode "$mode" --data "$data" --fold "$fold" --run "$run" \
      --epochs "$EPOCHS" --eval-every "$EVAL_EVERY" --device cuda:0 \
      > "$LOG_DIR/${name}.log" 2>&1
    echo "[$(date)] GPU $gpu completed $name"
    index=$((index + GPUS))
  done
}

for gpu in $(seq 0 $((GPUS - 1))); do
  run_gpu_queue "$gpu" &
done
wait
echo "All ${#jobs[@]} jobs completed."

