#!/usr/bin/env bash
# Download stock Qwen4-35B-A3B at a pinned commit into its own new folder, a few files at a time at a capped speed,
# and check every file against Hugging Face's own hashes: SHA-256 for the large files, the git blob hash for the
# small ones.
#
# Usage: bash qwen4-download-20261215.sh MANIFEST DEST [WORKERS] [RATE]
#   MANIFEST  tab-separated rows: path, size, lfs|git, hash, made from Hugging Face's file list at that commit.
#             Qwen's own Python files are left out: nothing here ever runs them.
#   DEST      a new, empty folder for the model
#   WORKERS   files fetched at the same time (default 4). One connection gets only 3 to 5 MB/s on the GEEKOM's
#             Wi-Fi, while the line itself gave about 72 MB/s to the Qwen3.6 download on 2026-12-09.
#   RATE      top speed of each file (curl --limit-rate, default 5M), so WORKERS x RATE caps the whole download
#             and the rest of the house keeps most of the line
# Run it again to resume: checked files are skipped and partial ones continue. By Astra.
set -uo pipefail
MANIFEST=$1 DEST=$2 WORKERS=${3:-4} RATE=${4:-5M}
BASE=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8
say() { echo "$(date '+%F %T') $*"; }

check() {  # FILE KIND HASH
  case $2 in
    lfs) [[ $(sha256sum "$1" | cut -d' ' -f1) == "$3" ]] ;;
    git) [[ $(git hash-object --no-filters "$1") == "$3" ]] ;;
    *) return 1 ;;
  esac
}

fetch() {  # PATH SIZE KIND HASH; succeeds once the file is in place and checked
  local path=$1 size=$2 kind=$3 hash=$4 out=$DEST/$1 have try t0
  if [[ -f $out ]]; then
    check "$out" "$kind" "$hash" && { say "$path checked earlier"; return 0; }
    say "$path failed its check; fetching it again"; mv -f "$out" "$out.bad"
  fi
  mkdir -p "$(dirname "$out")"; t0=$(date +%s)
  for try in 1 2 3 4 5 6; do
    have=$(stat -c %s "$out.part" 2>/dev/null || echo 0)
    (( have == size )) && break
    (( have > size )) && rm -f "$out.part"
    curl -L --fail -sS --connect-timeout 30 --retry 5 --retry-delay 20 --retry-all-errors -C - \
      --limit-rate "$RATE" -o "$out.part" "$BASE/$path" < /dev/null && continue
    say "$path: try $try stopped; waiting a minute"; sleep 60
  done
  have=$(stat -c %s "$out.part" 2>/dev/null || echo 0)
  (( have == size )) || { say "$path: $have of $size bytes after 6 tries"; return 1; }
  if check "$out.part" "$kind" "$hash"; then
    mv -f "$out.part" "$out"; say "$path checked ($size bytes, $(( ($(date +%s) - t0) / 60 )) min)"
  else
    mv -f "$out.part" "$out.bad"; say "$path: wrong hash, kept as $out.bad"; return 1
  fi
}

need=$(awk -F'\t' '{s += $2} END {printf "%d", s}' "$MANIFEST")
mkdir -p "$DEST"
free=$(df --output=avail -B1 "$DEST" | tail -1)
(( free > need + 50 * 1024 ** 3 )) || { say "not enough disk: $free bytes free, $need needed plus 50 GiB"; exit 1; }
say "start: $(wc -l < "$MANIFEST") files, $need bytes, $WORKERS at a time, each at most $RATE/s"
t0=$(date +%s); pids=()
for (( k = 0; k < WORKERS; k++ )); do
  ( awk -F'\t' -v k=$k -v w="$WORKERS" '(NR - 1) % w == k' "$MANIFEST" |
      while IFS=$'\t' read -r path size kind hash; do fetch "$path" "$size" "$kind" "$hash" || exit 1; done ) &
  pids+=($!)
done
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
(( bad == 0 )) || { say "stopped: a file could not be fetched or failed its check (see above); run again to resume"; exit 1; }
say "done: every file checked, in $(( ($(date +%s) - t0) / 60 )) min"
