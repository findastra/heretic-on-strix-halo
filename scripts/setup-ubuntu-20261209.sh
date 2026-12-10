#!/usr/bin/env bash
# setup-ubuntu-20261209.sh
#
# Sets up Heretic on Ubuntu 24.04 for an AMD Ryzen AI Max (Strix Halo, gfx1151), the way it was done for
# this guide, in one folder of the account that runs it. No sudo: run setup-ubuntu-root-20261209.sh once
# first (ROCm 7.2.1, the render group, GPU memory) and restart.
#
#   - Python 3.12 from Ubuntu (AMD's Linux wheels need 3.12), in a virtual environment
#   - PyTorch 2.9.1 / torchvision 0.24.0 / torchaudio 2.9.0 / triton 3.5.1 for ROCm 7.2.1, from
#     repo.radeon.com (the wheels AMD's Ryzen Linux guide names)
#   - Heretic 2.1.0 (pinned), with AMD's torch held so pip can't swap it for another build
#   - llama.cpp Ubuntu builds (Vulkan and ROCm), SHA-256 checked against GitHub; it stops if either
#     build, or GitHub's SHA-256 for it, is missing, and ends with an error if either build has no
#     llama-cli or lists no GPU (PyTorch and Heretic are installed by then)
#
# Usage:
#   bash scripts/setup-ubuntu-20261209.sh                        (installs into ~/astra-wisp)
#   ROOT=/data/heretic LLAMA_BUILD=b12600 bash scripts/setup-ubuntu-20261209.sh
#
# By Astra.

set -Eeuo pipefail

ROOT="${ROOT:-$HOME/astra-wisp}"
LLAMA_BUILD="${LLAMA_BUILD:-b12600}"
RADEON=https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1
WHEELS=(
  torch-2.9.1+rocm7.2.1.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl
  torchvision-0.24.0+rocm7.2.1.gitb919bd0c-cp312-cp312-linux_x86_64.whl
  torchaudio-2.9.0+rocm7.2.1.gite3c6ee2b-cp312-cp312-linux_x86_64.whl
  triton-3.5.1+rocm7.2.1.gita272dfa8-cp312-cp312-linux_x86_64.whl
)
CONSTRAINTS=(
  'torch==2.9.1+rocm7.2.1.lw.gitff65f5bc'
  'torchvision==0.24.0+rocm7.2.1.gitb919bd0c'
  'torchaudio==2.9.0+rocm7.2.1.gite3c6ee2b'
  'triton==3.5.1+rocm7.2.1.gita272dfa8'
)

step() { printf '\n== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }
trap 'echo; echo "STOPPED: line $LINENO failed: $BASH_COMMAND (logs in $ROOT/logs)"' ERR

fetch() {  # fetch URL FILE: download once, to a .part file first so a broken download is never kept
  [[ -s "$2" ]] && return 0
  curl -fL --retry 3 -o "$2.part" "$1"
  mv "$2.part" "$2"
}

# ---- Checks -----------------------------------------------------------------------------------
step "Checks"
if [[ $EUID -eq 0 ]]; then
  echo "Run this as the normal account, not root."
  exit 1
fi
if [[ " $(id -nG) " != *" render "* ]]; then
  echo "This account isn't in the render group yet: run setup-ubuntu-root-20261209.sh, then restart."
  exit 1
fi
if [[ ! -x /opt/rocm/bin/rocminfo ]]; then
  echo "ROCm 7.2.1 isn't installed: run setup-ubuntu-root-20261209.sh first."
  exit 1
fi
command -v python3.12 >/dev/null || { echo "python3.12 is missing (sudo apt install python3.12-venv)."; exit 1; }
pages="$(cat /sys/module/ttm/parameters/pages_limit 2>/dev/null || echo 0)"
echo "kernel $(uname -r); GPU shared-memory limit $(( pages * 4 / 1024 / 1024 )) GiB ($pages pages)"
rocm_out="$(/opt/rocm/bin/rocminfo 2>&1 || true)"
gpu_line="$(grep -m 1 -E '^[[:space:]]+Name:[[:space:]]+gfx' <<<"$rocm_out" || true)"
echo "rocminfo GPU: ${gpu_line:-none found}"
mkdir -p "$ROOT"/{downloads/wheels,downloads/llama.cpp,logs,llama.cpp}

# ---- Python -----------------------------------------------------------------------------------
step "Python virtual environment in $ROOT/venv"
[[ -x "$ROOT/venv/bin/python" ]] || python3.12 -m venv "$ROOT/venv"
PY="$ROOT/venv/bin/python"
if ! "$PY" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
  echo "$ROOT/venv runs Python $("$PY" -c 'import platform; print(platform.python_version())' 2>/dev/null || echo '(unknown)'),"
  echo "but AMD's wheels need 3.12. Move that folder aside (or pick another ROOT) and run this again."
  exit 1
fi
venv_ok='import sys, pip; sys.exit(sys.prefix == sys.base_prefix)'   # a real venv, with its own pip
if ! "$PY" -c "$venv_ok" >/dev/null 2>&1; then
  echo "$ROOT/venv is incomplete (an earlier run cut short?); making it again over the top."
  python3.12 -m venv "$ROOT/venv"
  "$PY" -c "$venv_ok"
fi
"$PY" -m pip install --no-cache-dir --upgrade pip wheel > "$ROOT/logs/01-pip-upgrade.log" 2>&1

# ---- PyTorch on ROCm --------------------------------------------------------------------------
step "PyTorch 2.9.1 for ROCm 7.2.1 (AMD's Linux wheels, about 2 GB)"
for w in "${WHEELS[@]}"; do
  fetch "$RADEON/${w//+/%2B}" "$ROOT/downloads/wheels/$w"
done
# The inner quotes keep bash 5.2 from reading an "&" in ROOT as "the matched text".
"$PY" -m pip install --no-cache-dir "${WHEELS[@]/#/"$ROOT/downloads/wheels/"}" > "$ROOT/logs/02-torch.log" 2>&1

# ---- Heretic ----------------------------------------------------------------------------------
step "Heretic 2.1.0, with AMD's torch held in place"
printf '%s\n' "${CONSTRAINTS[@]}" > "$ROOT/constraints.txt"
"$PY" -m pip install --no-cache-dir 'heretic-llm==2.1.0' -c "$ROOT/constraints.txt" > "$ROOT/logs/03-heretic.log" 2>&1
"$PY" -m pip freeze > "$ROOT/logs/pip-freeze.txt"
"$PY" -c "import torch, importlib.metadata as m; print('torch', torch.__version__, 'hip', torch.version.hip, 'GPU:', torch.cuda.is_available()); print('heretic', m.version('heretic-llm'))"

# ---- llama.cpp --------------------------------------------------------------------------------
step "llama.cpp $LLAMA_BUILD, Vulkan and ROCm Ubuntu builds, SHA-256 checked"
assets="$ROOT/downloads/llama.cpp/assets-$LLAMA_BUILD.tsv"
"$PY" - "$LLAMA_BUILD" > "$assets" <<'PY'
import json, re, sys, urllib.request
build = sys.argv[1]
req = urllib.request.Request(
    f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{build}",
    headers={"User-Agent": "setup-ubuntu-20261209.sh"},
)
rel = json.load(urllib.request.urlopen(req, timeout=60))
rows, problems = [], []
for kind in ("vulkan", "rocm"):
    pattern = re.compile(rf"^llama-{re.escape(build)}-bin-ubuntu-{kind}(-[\d.]+)?-x64\.tar\.gz$")
    asset = next((a for a in rel["assets"] if pattern.match(a["name"])), None)
    if asset is None:
        problems.append(f"no Ubuntu {kind} build in {build}")
        continue
    digest = asset.get("digest") or ""
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        problems.append(f"GitHub gives no SHA-256 for {asset['name']}")
        continue
    rows.append((kind, asset["name"], asset["browser_download_url"], digest.removeprefix("sha256:")))
if problems:
    sys.exit("Nothing downloaded: " + "; ".join(problems) + ". Pick another LLAMA_BUILD.")
for row in rows:
    print(*row, sep="\t")
PY
if [[ "$(wc -l < "$assets")" -ne 2 ]]; then
  echo "Expected the Vulkan and ROCm builds of $LLAMA_BUILD; got $(wc -l < "$assets"). Nothing downloaded."
  exit 1
fi
problems=()
while IFS=$'\t' read -r kind name url sha; do
  f="$ROOT/downloads/llama.cpp/$name"
  if [[ ! "$sha" =~ ^[0-9a-f]{64}$ ]]; then
    echo "No SHA-256 for $name; stopping before the download."
    exit 1
  fi
  fetch "$url" "$f"
  if ! echo "$sha  $f" | sha256sum -c -; then
    rm -f "$f"
    echo "SHA-256 mismatch for $name: deleted it, so a second run downloads it fresh."
    exit 1
  fi
  # Unpack into a new folder, then swap it in, so nothing from an earlier copy survives.
  dest="$ROOT/llama.cpp/$LLAMA_BUILD-$kind"
  new="$(mktemp -d "$ROOT/llama.cpp/.unpacking-XXXXXX")"
  if ! tar -xzf "$f" -C "$new"; then
    rm -rf "$new"
    echo "Couldn't unpack $name; any earlier copy in $dest is left as it was."
    exit 1
  fi
  rm -rf "$dest"
  mv -T -- "$new" "$dest"
  cli="$(find "$dest" -type f -name llama-cli -print -quit)"
  if [[ -z "$cli" ]]; then
    problems+=("no llama-cli in $name")
    continue
  fi
  status=0
  "$cli" --list-devices </dev/null > "$ROOT/logs/llama-$kind-devices.txt" 2>&1 || status=$?
  echo "$kind build, devices:"
  sed 's/^/  /' "$ROOT/logs/llama-$kind-devices.txt"
  if (( status != 0 )) || ! grep -qE '^[[:space:]]*(Vulkan|ROCm|HIP)[0-9]+:' "$ROOT/logs/llama-$kind-devices.txt"; then
    problems+=("the $kind build lists no GPU (exit $status)")
  fi
done < "$assets"

if (( ${#problems[@]} )); then
  step "Finished, with problems"
  printf '  - %s\n' "${problems[@]}"
  echo "PyTorch and Heretic are installed; only the llama.cpp builds above need a look (see the README)."
  exit 1
fi
step "Done"
echo "Next: $PY scripts/check_gpu.py, then the Heretic smoke test (see the README)."
