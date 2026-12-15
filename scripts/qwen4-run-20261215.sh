#!/usr/bin/env bash
# Heresiarch's first Qwen4 run, start to finish, on the GEEKOM:
#   1. Wisp's chat off (only if it is on; it comes back on at the end, whatever happens in between),
#   2. a first load with memory watched (qwen4-load-test-20261215.py), which must pass before anything else,
#   3. the Heretic search through the Qwen4 port (configs/heresiarch-qwen4-mpoa-moe-20261215.toml), which stops at
#      Heretic's trial menu on purpose, so picking and saving a trial is a later step,
#   4. Wisp's chat on again.
# Steps 2 and 3 each run under the GPU lock and the memory watch of heretic-job-supervisor-20261210.py, in the Qwen4
# venv. Start it detached, for example:
#   setsid -f nohup bash qwen4-run-20261215.sh KIT RUN [START_AT] >> ~/astra-wisp/logs/qwen4-run-$(date +%Y%m%d).log 2>&1 < /dev/null
# KIT       a copy of heretic-on-strix-halo (git archive) at a commit that has this script
# RUN       a new folder for the run, for example ~/astra-wisp/runs/heresiarch-qwen4-mpoa-moe-$(date +%Y%m%d)
# START_AT  optional: wait until then before doing anything (anything `date -d` reads, e.g. "2026-12-20 23:10")
# By Astra.
set -uo pipefail
[ $# -eq 2 ] || [ $# -eq 3 ] || { echo "usage: bash $0 KIT RUN [START_AT]"; exit 2; }
KIT=$(realpath -e "$1") || exit 2
RUN=$(realpath -m "$2")
START_AT=${3:-}
ROOT=$HOME/astra-wisp
PYQ=$ROOT/venv-qwen4-20261215/bin/python
CHAT=$HOME/heretic-on-strix-halo/scripts/wisp-chat/wisp-chat-server-20261210.py
SUP=$KIT/scripts/heretic-job-supervisor-20261210.py
CONFIG=$KIT/configs/heresiarch-qwen4-mpoa-moe-20261215.toml
DOWNLOAD_LOG=$ROOT/logs/qwen4-download-20261215.log
LOCK=$ROOT/gpu-20261210.lock
MIN_LOAD_HEADROOM_GIB=6  # the load test's lowest available memory must stay above this for the run to start
say() { echo "$(date '+%F %T') $*"; }
# No compiled code from the Hugging Face Hub. transformers 5.27.1 and bitsandbytes can fetch "kernels" (native code)
# from the Hub and load them by themselves: transformers for some layers, unless USE_HUB_KERNELS is off, and
# bitsandbytes for its CPU 4-bit code whenever it is imported on a CPU with AVX512-BF16, as the GEEKOM's is. Neither is
# needed here, so transformers' are switched off, and bitsandbytes' one is pointed at a folder that doesn't exist
# (it then falls back to its own code, with a warning).
export USE_HUB_KERNELS=NO
export LOCAL_KERNELS="kernels-community/quantization-bitsandbytes=$ROOT/no-hub-kernels"
[[ -e $ROOT/no-hub-kernels ]] && { say "$ROOT/no-hub-kernels must not exist"; exit 1; }

for f in "$PYQ" "$CHAT" "$SUP" "$CONFIG" "$KIT/scripts/heretic-qwen4-20261215.py" "$KIT/scripts/qwen4-load-test-20261215.py"; do
  [[ -e $f ]] || { say "missing: $f"; exit 1; }
done
[[ -e $RUN ]] && { say "$RUN exists already; a new run needs a new folder"; exit 1; }

if [[ -n $START_AT ]]; then
  target=$(date -d "$START_AT" +%s) || { say "can't read the start time: $START_AT"; exit 2; }
  say "waiting until $(date -d "@$target" '+%F %T')"
  while (( $(date +%s) < target )); do sleep 30; done
fi

if ! tail -n 1 "$DOWNLOAD_LOG" 2>/dev/null | grep -q "done: every file checked"; then
  say "the Qwen4 download is not complete (last line of $DOWNLOAD_LOG: $(tail -n 1 "$DOWNLOAD_LOG" 2>/dev/null))"
  exit 1
fi

mkdir -p "$RUN/load-test" || exit 1
cp "$CONFIG" "$RUN/config.toml" && cp "$CONFIG" "$RUN/load-test/config.toml" || exit 1

chat_was_on=0
python3 "$CHAT" status > /dev/null 2>&1 && chat_was_on=1
chat_back() {
  if (( chat_was_on )); then
    say "starting Wisp's chat again"
    python3 "$CHAT" start
    say "chat start: exit $?"
  else
    say "Wisp's chat was off before the run, so it stays off"
  fi
}
if (( chat_was_on )); then
  say "stopping Wisp's chat"
  python3 "$CHAT" stop || { say "could not stop Wisp's chat; nothing started"; exit 1; }
fi
trap chat_back EXIT
trap 'say "stopped by a signal"; exit 143' TERM INT HUP
flock -w 180 "$LOCK" true || { say "the GPU lock is still held 3 minutes after the chat stopped; nothing started"; exit 1; }

say "step 2: the first load, memory watched"
python3 -I "$SUP" "$RUN/load-test" "$RUN/load-test/load-test.log" --foreground \
  --python "$PYQ" --wrapper "$KIT/scripts/qwen4-load-test-20261215.py"
code=$?
lowest=$(sed -n 's/^lowest available: \([0-9.]*\) GiB.*/\1/p' "$RUN/load-test/load-test.log" | tail -n 1)
say "load test: exit $code, lowest available memory ${lowest:-unknown} GiB"
if (( code != 0 )) || [[ -z $lowest ]] || ! awk -v l="$lowest" -v m="$MIN_LOAD_HEADROOM_GIB" 'BEGIN { exit !(l > m) }'; then
  say "the first load did not pass (it needs exit 0 and more than $MIN_LOAD_HEADROOM_GIB GiB left), so no run"
  exit 1
fi

say "step 3: the Heretic search"
python3 -I "$SUP" "$RUN" "$RUN/heretic.log" --foreground \
  --python "$PYQ" --wrapper "$KIT/scripts/heretic-qwen4-20261215.py"
say "the search ended: exit $? (it stops at the trial menu on purpose; see $RUN/heretic.log)"
