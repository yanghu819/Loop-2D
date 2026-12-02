#!/usr/bin/env bash
# Single-node or multi-node FSDP2 distributed launcher for scripts/train_looped_moe.py
set -euo pipefail
export PYTHONUNBUFFERED=1 NCCL_DEBUG=WARN HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PY="${PYTHON_BIN:-python3}"

NNODES="${NODES:-${WORLD_SIZE:-1}}"
NODE_RANK="${RANK:-0}"
MADDR="${MASTER_ADDR:-127.0.0.1}"
MPORT="${MASTER_PORT:-29542}"
NGPUS="${NPROC_PER_NODE:-8}"

echo "[run_pod_train_moe] nnodes=$NNODES node_rank=$NODE_RANK nproc=$NGPUS master=$MADDR:$MPORT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

if [ "$NNODES" = "1" ]; then
  exec "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NGPUS" \
    scripts/train_looped_moe.py "$@"
else
  exec "$PY" -m torch.distributed.run --nnodes="$NNODES" --node_rank="$NODE_RANK" \
    --master_addr="$MADDR" --master_port="$MPORT" --nproc_per_node="$NGPUS" \
    scripts/train_looped_moe.py "$@"
fi
