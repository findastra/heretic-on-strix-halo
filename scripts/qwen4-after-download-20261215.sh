#!/usr/bin/env bash
# After the Qwen4 download: wait for qwen4-download-20261215.sh to end and, if every file checked, make stock Qwen4's
# Q8_0 GGUF with llama.cpp b13304's converter. It runs at low priority beside Wisp's chat and never touches the GPU:
# the converter reads the weights through the page cache, and convert-to-gguf-20261210.py stops it if free memory
# falls under 20 GiB.
#
# Usage: bash qwen4-after-download-20261215.sh KIT DOWNLOAD_LOG MODEL OUTFILE
#   KIT  a copy of heretic-on-strix-halo (git archive) whose convert-to-gguf-20261210.py takes --converter
# By Astra.
set -uo pipefail
KIT=$1 LOG=$2 MODEL=$3 OUT=$4
say() { echo "$(date '+%F %T') $*"; }

say "waiting for the download to end ($LOG)"
while pgrep -f "^bash $HOME/astra-wisp/runs/qwen4-download-20261215.sh" > /dev/null; do sleep 60; done
last=$(tail -n 1 "$LOG")
if [[ $last != *"done: every file checked"* ]]; then
  say "the download did not finish cleanly, so no GGUF: $last"
  exit 1
fi
say "download finished: ${last#* * }"
python3 "$KIT/scripts/convert-to-gguf-20261210.py" "$MODEL" "$OUT" --outtype q8_0 \
  --converter "$HOME/astra-wisp/llama.cpp/b13304-src/convert_hf_to_gguf.py" \
  --python "$HOME/astra-wisp/venv-qwen4-20261215/bin/python"
code=$?
say "conversion exit $code"
exit $code
