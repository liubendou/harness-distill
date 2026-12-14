#!/usr/bin/env bash
set -euo pipefail
cd /root/work

echo "[1/3] Preparing Python 3.12 virtualenv via uv..."
uv venv --clear --python 3.12 /root/work/.venv
source /root/work/.venv/bin/activate

echo "[2/3] Installing Blackwell PyTorch (domestic Tsinghua/NJU mirror) + Unsloth..."
# Default PyPI torch on Tsinghua (2026 wheels bundle cu128/cu129 sm_120!)
# Fallback to NJU cu128 mirror if needed.
uv pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple torch torchvision torchaudio

python -c "
import torch
print('TORCH:', torch.__version__, 'CUDA:', torch.version.cuda, 'AVAIL:', torch.cuda.is_available(), 'CAP:', torch.cuda.get_device_capability(0))
x = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16)
y = x @ x.T
print('BLACKWELL SM_120 MATMUL OK:', y.shape)
"

uv pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  unsloth unsloth_zoo trl peft accelerate bitsandbytes datasets \
  huggingface_hub hf_transfer sentencepiece protobuf gguf safetensors ninja packaging

echo "[3/3] Verifying Unsloth + GPU stack on RTX 6000D..."
python -c "
import torch, unsloth, transformers, trl, peft, bitsandbytes, gguf
print('STACK OK -> unsloth:', unsloth.__version__, 'transformers:', transformers.__version__, 'trl:', trl.__version__, 'peft:', peft.__version__)
"
echo "=== ENV READY ==="
