#!/usr/bin/env bash
set -euo pipefail

SEEDS="${SEEDS:-42,43,44}"
TAN_EPOCHS="${TAN_EPOCHS:-12}"
TRANSFORMER_EPOCHS="${TRANSFORMER_EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-16}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

echo "[Pre-flight] Checking GPU, CUDA BF16 kernel support..."
"$PYTHON_BIN" - <<'PY'
import torch
from packaging.version import Version
assert torch.cuda.is_available(), "CUDA GPU not available"
assert Version(torch.__version__.split("+")[0]) >= Version("2.7"), f"Need PyTorch >=2.7, got {torch.__version__}"
assert torch.cuda.is_bf16_supported(), "GPU does not support BF16"
# Catch Blackwell sm_120 kernel mismatch immediately before training
a = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
b = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
c = a @ b
torch.cuda.synchronize()
assert torch.isfinite(c).all(), "BF16 matmul sanity check failed"
print(f"GPU OK: {torch.cuda.get_device_name(0)} | torch={torch.__version__} | cuda={torch.version.cuda}")
PY

if [[ ! -f "data/binary_v1/dataset_stats.json" ]]; then
  echo "[Step 1/5] Building data/binary_v1/..."
  "$PYTHON_BIN" scripts/binary/build_binary_dataset.py
else
  echo "[Step 1/5] Found data/binary_v1/dataset_stats.json (skipping build)"
fi

echo "[Step 2/5] Extracting G0 consensus subspaces (PhoBERT-v2 & XLM-R-large)..."
"$PYTHON_BIN" -m src.binary.gips_extractor --skip-existing --batch-size "$BATCH_SIZE"

echo "[Step 3/5] Running Tier 1/2a baselines (R01-R03, epochs=${TAN_EPOCHS}, seeds=${SEEDS})..."
"$PYTHON_BIN" scripts/binary/train_tan_baselines.py --skip-existing --epochs "$TAN_EPOCHS" --seeds "$SEEDS"

echo "[Step 4/5] Running Transformer & PEFT suite (R04-R11, epochs=${TRANSFORMER_EPOCHS}, seeds=${SEEDS})..."
"$PYTHON_BIN" scripts/binary/train_transformer_suite.py --skip-existing --epochs "$TRANSFORMER_EPOCHS" --seeds "$SEEDS" --batch-size "$BATCH_SIZE"

echo "[Step 5/5] Summarizing tables, significance tests, and figures..."
"$PYTHON_BIN" scripts/binary/summarize_hypothesis_chain.py

echo "DONE! Outputs written under results/binary_v1/"
