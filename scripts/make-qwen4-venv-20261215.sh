#!/usr/bin/env bash
# The Qwen4 port's own Python venv on the GEEKOM, beside Wisp's venv, which stays as it is.
#
# Usage: bash make-qwen4-venv-20261215.sh KIT
#   KIT  a copy of heretic-on-strix-halo (git archive), for configs/qwen4-port-requirements-20261215.txt
#
# It reuses AMD's ROCm 7.2.1 wheels that setup-ubuntu-20261209.sh kept in ~/astra-wisp/downloads/wheels, and
# ~/astra-wisp/constraints.txt holds them in place so pip can't swap torch for another build. Heretic 2.1.0 goes in
# with --no-deps, because transformers 5.27.1 needs huggingface-hub 2.x and Heretic asks for 1.33. By Astra.
set -euo pipefail
KIT=$1
ROOT=$HOME/astra-wisp
VENV=$ROOT/venv-qwen4-20261215
W=$ROOT/downloads/wheels
REQ=$KIT/configs/qwen4-port-requirements-20261215.txt
[[ -f $REQ ]] || { echo "no $REQ"; exit 1; }
[[ -e $VENV ]] && { echo "$VENV is there already; leaving it alone"; exit 1; }

echo "$(date '+%F %T') making $VENV"
python3.12 -m venv "$VENV"
PY=$VENV/bin/python
"$PY" -m pip install --no-cache-dir --upgrade pip wheel
"$PY" -m pip install --no-cache-dir \
  "$W/torch-2.9.1+rocm7.2.1.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl" \
  "$W/torchvision-0.24.0+rocm7.2.1.gitb919bd0c-cp312-cp312-linux_x86_64.whl" \
  "$W/torchaudio-2.9.0+rocm7.2.1.gite3c6ee2b-cp312-cp312-linux_x86_64.whl" \
  "$W/triton-3.5.1+rocm7.2.1.gita272dfa8-cp312-cp312-linux_x86_64.whl"
"$PY" -m pip install --no-cache-dir -r "$REQ" -c "$ROOT/constraints.txt"
"$PY" -m pip install --no-cache-dir 'heretic-llm==2.1.0' --no-deps

echo "== pip check (Heretic's own huggingface-hub pin is the one expected complaint):"
"$PY" -m pip check || true
"$PY" -I - <<'EOF'
import importlib.metadata as m
import huggingface_hub
import torch
import transformers
from transformers import CONFIG_MAPPING, Qwen4MoeForConditionalGeneration  # noqa: F401
CONFIG_MAPPING["qwen4_moe"]
print("torch", torch.__version__, "| hip", torch.version.hip)
print("transformers", transformers.__version__, "| huggingface-hub", huggingface_hub.__version__,
      "| heretic", m.version("heretic-llm"))
print("qwen4_moe ok")
EOF
echo "$(date '+%F %T') done"
