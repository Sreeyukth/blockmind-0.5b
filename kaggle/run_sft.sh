#!/usr/bin/env bash
# Kaggle T4 runner for BlockMind SFT (M3). Launched by kaggle/kernel_main.py, which extracts the
# project bundle (code + data/processed/*.jsonl) and sets BUNDLE.
#
# Usage: run_sft.sh MODE [MODE ...]   modes run in order in one GPU session; a failed mode is
# recorded and the next mode still runs (queue waits on Kaggle are long, so we batch work).
#   overfit: 32 train records, 400 steps; pass = greedy exact match 100% on those 32 (D-013)
#   pilot  : 300 steps on 4,800 records to measure throughput/VRAM + offline eval on 500 val + 20 DEV games
#   main   : full run per configs/sft.yaml (+ any MAIN_OVERRIDES), 500 val + 200 DEV games
#   main_v2: main SFT run on prompt-v2 (D-019), 500 val + 100 DEV games
#   pilot_v2 / pilot_v1long: prompt A/B (decisions.md D-018): 600 steps x 16 at lr 5e-4, same
#            records, eval loss every 150 steps, 500 val + 50 DEV games, prompt-v2 vs prompt-v1
set -uo pipefail
[ $# -ge 1 ] || { echo "usage: run_sft.sh MODE [MODE ...]"; exit 2; }
BUNDLE="${BUNDLE:?set BUNDLE to the extracted bundle directory}"
WORK=/kaggle/working/blockmind
OUT=/kaggle/working/out
MODEL=Qwen/Qwen2.5-0.5B-Instruct
mkdir -p "$OUT"

echo "== GPUs present"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# Kaggle "GPU T4 x2" exposes two GPUs; HF Trainer would silently wrap the model in DataParallel,
# which doubles the effective batch and crashed in Triton on 2026-12-08 (decisions.md D-014, D-015).
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -rf "$WORK" && cp -r "$BUNDLE" "$WORK" && cd "$WORK" || exit 1

# Keep Kaggle's CUDA torch; pin the HF stack to the versions validated locally (uv.lock).
pip install -q "transformers==5.26.0" "peft==0.22.0" "accelerate==1.16.0" "pyyaml>=6.0.4" || exit 1
export PYTHONPATH="$WORK/src${PYTHONPATH:+:$PYTHONPATH}"
python - <<'EOF' || exit 1
import os, sys, torch, transformers, peft, accelerate
print("python", sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda,
      "transformers", transformers.__version__, "peft", peft.__version__, "accelerate", accelerate.__version__)
print("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES"), "device_count", torch.cuda.device_count(),
      "device", torch.cuda.get_device_name(0))
assert torch.cuda.device_count() == 1, "expected exactly one visible GPU"
EOF

run_mode() {
  local MODE=$1 RUN START TRAIN_END END N_GAMES PV=prompt-v1
  local AB="max_steps=600 n_train=9600 lr=5.0e-4 eval_steps=150 save_steps=0"
  START=$(date +%s)
  case "$MODE" in
    overfit)
      RUN=sft_overfit_t4
      python -m blockmind.training.sft --config configs/sft_overfit.yaml \
        --override run_name=$RUN output_root=$OUT max_steps=400 epochs=50 lr_scheduler=constant \
                   per_device_batch_size=4 grad_accum=1 gradient_checkpointing=false || return 1
      python -m blockmind.training.offline_eval --model $MODEL --adapter $OUT/$RUN/adapter \
        --data data/processed/train.jsonl --n 32 --subsample-seed 0 --batch-size 32 \
        --out $OUT/$RUN/offline_eval_train32.json || return 1
      END=$(date +%s)
      echo "{\"mode\":\"overfit\",\"total_gpu_seconds\":$((END-START))}" | tee $OUT/$RUN/gpu_time.json
      return 0 ;;
    pilot)
      RUN=sft_pilot; N_GAMES=20
      python -m blockmind.training.sft --config configs/sft.yaml \
        --override run_name=$RUN output_root=$OUT max_steps=300 n_train=4800 eval_steps=100 save_steps=0 || return 1 ;;
    main)
      RUN=sft_main; N_GAMES=200
      # shellcheck disable=SC2086
      python -m blockmind.training.sft --config configs/sft.yaml \
        --override run_name=$RUN output_root=$OUT ${MAIN_OVERRIDES:-} || return 1 ;;
    pilot_v2)
      RUN=sft_pilot_v2; N_GAMES=50; PV=prompt-v2
      # shellcheck disable=SC2086
      python -m blockmind.training.sft --config configs/sft.yaml \
        --override run_name=$RUN output_root=$OUT prompt_version=$PV max_length=1408 $AB || return 1 ;;
    pilot_v1long)
      RUN=sft_pilot_v1long; N_GAMES=50
      # shellcheck disable=SC2086
      python -m blockmind.training.sft --config configs/sft.yaml \
        --override run_name=$RUN output_root=$OUT prompt_version=$PV $AB || return 1 ;;
    main_v2)
      # Main SFT run (decisions.md D-019): prompt-v2, 3,300 steps x 16 = 52,800 records (one pass),
      # lr 5e-4 cosine as in the pilot; about 4.7 h of training on a T4, inside the 6 h SFT budget.
      RUN=sft_main_v2; N_GAMES=100; PV=prompt-v2
      python -m blockmind.training.sft --config configs/sft.yaml \
        --override run_name=$RUN output_root=$OUT prompt_version=$PV max_length=1408 \
                   n_train=52800 max_steps=3300 lr=5.0e-4 eval_steps=500 save_steps=500 || return 1 ;;
    *) echo "unknown mode $MODE"; return 2 ;;
  esac
  TRAIN_END=$(date +%s)
  python -m blockmind.training.offline_eval --model $MODEL --adapter $OUT/$RUN/adapter \
    --data data/processed/val.jsonl --n 500 --batch-size 32 --prompt-version $PV \
    --out $OUT/$RUN/offline_eval_val500.json || return 1
  python -m blockmind.experiments.eval_llm --model $MODEL --adapter $OUT/$RUN/adapter \
    --seed-set DEV_SEEDS --n $N_GAMES --max-pieces 500 --batch-size 64 --prompt-version $PV \
    --out $OUT/$RUN/dev_games_${N_GAMES}.json || return 1
  END=$(date +%s)
  echo "{\"mode\":\"$MODE\",\"train_seconds\":$((TRAIN_END-START)),\"total_gpu_seconds\":$((END-START))}" \
    | tee $OUT/$RUN/gpu_time.json
}

STATUS=0
for MODE in "$@"; do
  echo "================ MODE $MODE ================"
  if run_mode "$MODE"; then echo "MODE $MODE: OK"; else echo "MODE $MODE: FAILED"; STATUS=1; fi
done
cd /kaggle/working && tar czf out_all.tgz out && ls -lh out_all.tgz
exit $STATUS
