#!/usr/bin/env bash
# setup-ubuntu-root-20261209.sh
#
# One-time setup, as root, of a Ryzen AI Max+ 395 (Strix Halo, gfx1151) box with 128 GB for the Heretic
# runs in this guide. Run it once at the box itself, right after installing Ubuntu 24.04.4 Desktop, with
# the SSH public key of the computer that will do the rest of the setup next to it:
#
#     sudo bash setup-ubuntu-root-20261209.sh [key.pub]
#
# With no key named, it uses the one .pub file in its own folder (for example on the USB stick).
# It copies itself and the key to /root/setup-ubuntu-root-20261209 and runs from there, so the stick can
# come out. To run it again later: sudo bash /root/setup-ubuntu-root-20261209/setup-ubuntu-root-20261209.sh
# Everything it prints also goes to /var/log/setup-ubuntu-root-20261209.log, and a copy of that log goes
# to the new account's home so the rest of the setup can read it over SSH.
#
# What it does, in order (every step is safe to run again):
#   1. SSH server on, keys only: no password logins over the network, no root login.
#   2. A standard account "wisp" (not an administrator) that can only log in with that key. It and the
#      account that ran sudo join the render and video groups (GPU access).
#   3. GPU memory: kernel options amdgpu.gttsize=114688 ttm.pages_limit=29360128, so the GPU can use up
#      to 112 GB of the 128 GB as shared memory. Set the BIOS UMA Frame buffer Size to 512M as well.
#   4. No sleep or hibernate, so overnight runs aren't cut off.
#   5. Updates, including the newest kernel (AMD needs 6.17.0-19.19~24.04.2 or newer on 24.04 for this
#      chip), and the tools the runs use. Services restart as the updates need (needrestart, automatic).
#   6. AMD ROCm 7.2.1 with AMD's own installer and the inbox kernel driver (--no-dkms), as AMD's Ryzen
#      guide says. The installer's apt sources (repo.radeon.com) stay set up for ROCm updates.
#   7. Restarts after 60 seconds. If any step fails it stops there, says which, and restarts nothing.
#
# By Astra.

set -Eeuo pipefail

NAME=setup-ubuntu-root-20261209
LOG="/var/log/$NAME.log"
WORK="/root/$NAME"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROCM_DEB=amdgpu-install_7.2.1.70201-1_all.deb
ROCM_URL="https://repo.radeon.com/amdgpu-install/7.2.1/ubuntu/noble/$ROCM_DEB"
GPU_ARGS="amdgpu.gttsize=114688 ttm.pages_limit=29360128"
AMD_MIN_HWE_KERNEL="6.17.0-19.19~24.04.2"
RUN_USER=wisp

step() { printf '\n== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }

copy_log() {
  local home
  home="$(getent passwd "$RUN_USER" | cut -d: -f6)" || return 0
  [[ -n "$home" && -d "$home" ]] || return 0
  install -m 644 -o "$RUN_USER" -g "$RUN_USER" "$LOG" "$home/$NAME.log" || true
}

fail() {
  trap - ERR
  echo
  echo "STOPPED: line $2 failed (exit $1): $3"
  echo "Nothing was restarted. The whole log is $LOG"
  sleep 1
  copy_log
  exit "$1"
}

APT_WAITED_OUT=0
wait_for_apt() {  # Ubuntu's own updaters may hold the package locks for a while after the first login
  local i
  if (( APT_WAITED_OUT )); then return 0; fi
  for ((i = 0; i < 180; i++)); do
    fuser /var/lib/dpkg/lock-frontend /var/lib/dpkg/lock /var/lib/apt/lists/lock >/dev/null 2>&1 || return 0
    if (( i == 0 )); then echo "Waiting for Ubuntu's own updater to finish (up to 15 minutes)..."; fi
    sleep 5
  done
  APT_WAITED_OUT=1
  echo "The package locks are still busy after 15 minutes; going on (apt-get waits for its own locks)."
}

apt_update() {  # apt-get's lock timeout covers dpkg's locks, not the package lists' lock, so retry too
  local i
  for i in 1 2 3 4 5; do
    wait_for_apt
    if "${APT[@]}" update; then return 0; fi
    echo "apt-get update failed (try $i of 5); trying again in 20 seconds"
    sleep 20
  done
  return 1
}

# ---- Before changing anything -----------------------------------------------------------------
if [[ $EUID -ne 0 ]]; then
  echo "Run it with sudo:  sudo bash $0"
  exit 1
fi
. /etc/os-release
if [[ "${ID:-}" != ubuntu || "${VERSION_ID:-}" != 24.04 ]]; then
  echo "This is for Ubuntu 24.04; this computer runs ${PRETTY_NAME:-something else}. Nothing changed."
  exit 1
fi
if ! grep -qi 'Ryzen AI Max' /proc/cpuinfo; then
  echo "This is for a Ryzen AI Max (Strix Halo) box; this CPU is different. Nothing changed."
  exit 1
fi

KEY="${1:-}"
if [[ -z "$KEY" ]]; then
  shopt -s nullglob
  keys=("$HERE"/*.pub)
  shopt -u nullglob
  if (( ${#keys[@]} != 1 )); then
    echo "Put exactly one SSH public key (.pub) next to this script, or name it: sudo bash $0 key.pub"
    exit 1
  fi
  KEY="${keys[0]}"
fi
KEY_LINE="$(tr -d '\r' < "$KEY" | sed -n '1{s/^\xEF\xBB\xBF//;p}')"
if ! ssh-keygen -l -f <(printf '%s\n' "$KEY_LINE") >/dev/null 2>&1; then
  echo "$KEY isn't an SSH public key. Nothing changed."
  exit 1
fi

# Run from a copy in $WORK: the stick can come out, and a second run works the same way.
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
if [[ "$SELF" != "$WORK/$NAME.sh" && -z "${SETUP_FROM_COPY:-}" ]]; then
  mkdir -p "$WORK"
  cp -f "$SELF" "$WORK/$NAME.sh"
  printf '%s\n' "$KEY_LINE" > "$WORK/key.pub"
  exec env SETUP_FROM_COPY=1 bash "$WORK/$NAME.sh" "$WORK/key.pub"
fi

# From here on: everything is logged, nothing waits for the keyboard, and any error stops the run.
exec > >(tee -a "$LOG") 2>&1 </dev/null
trap 'fail $? $LINENO "$BASH_COMMAND"' ERR

step "Running from $WORK. You can take the stick out now."
echo "Key: $(ssh-keygen -l -f "$WORK/key.pub" | awk '{print $1, $2, $NF}')"

export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a
APT=(apt-get -y -o DPkg::Lock::Timeout=900 -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold)

# ---- 1. SSH server, keys only -----------------------------------------------------------------
step "1. SSH server, keys only"
apt_update
wait_for_apt
"${APT[@]}" install openssh-server
cat > /etc/ssh/sshd_config.d/10-keys-only-20261209.conf <<'EOF'
# setup-ubuntu-root-20261209.sh: SSH logins with keys only.
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
EOF
install -d -m 0755 /run/sshd   # sshd -t needs it, and it only exists once sshd has run
sshd -t
systemctl try-restart ssh.service
if [[ -z "$(ss -Hltn 'sport = :22')" ]]; then
  systemctl start ssh.socket 2>/dev/null || systemctl start ssh.service
fi
echo "SSH listening on: $(ss -Hltn 'sport = :22' | awk '{print $4}' | paste -sd' ' -)"

# ---- 2. The run account: standard user, key only ----------------------------------------------
step "2. Account $RUN_USER: standard user, logs in with the key only"
if ! id -u "$RUN_USER" >/dev/null 2>&1; then
  useradd --create-home --shell /bin/bash --comment "Heretic runs" "$RUN_USER"
fi
usermod --password '*' "$RUN_USER"
usermod -aG render,video "$RUN_USER"
home="$(getent passwd "$RUN_USER" | cut -d: -f6)"
install -d -m 700 -o "$RUN_USER" -g "$RUN_USER" "$home/.ssh"
touch "$home/.ssh/authorized_keys"
grep -qxF -- "$KEY_LINE" "$home/.ssh/authorized_keys" || printf '%s\n' "$KEY_LINE" >> "$home/.ssh/authorized_keys"
chown "$RUN_USER:$RUN_USER" "$home/.ssh/authorized_keys"
chmod 600 "$home/.ssh/authorized_keys"
if [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != root ]]; then
  usermod -aG render,video "$SUDO_USER"
fi
groups_now=" $(id -nG "$RUN_USER") "
echo "$RUN_USER is in:$groups_now"
if [[ "$groups_now" == *" sudo "* || "$groups_now" == *" admin "* ]]; then
  echo "WARNING: $RUN_USER is an administrator; it should be a standard account."
fi

# ---- 3. GPU memory ----------------------------------------------------------------------------
step "3. GPU memory: up to 112 GB shared ($GPU_ARGS)"
mkdir -p /etc/default/grub.d
cat > /etc/default/grub.d/90-gpu-memory-20261209.cfg <<EOF
# setup-ubuntu-root-20261209.sh: let the GPU use up to 112 GB of system memory (GTT).
# Pair it with BIOS UMA Frame buffer Size 512M. To undo: delete this file, run update-grub, restart.
GRUB_CMDLINE_LINUX_DEFAULT="\$GRUB_CMDLINE_LINUX_DEFAULT $GPU_ARGS"
EOF
update-grub
mem_gb="$(awk '/^MemTotal/ {printf "%d", $2 / 1048576}' /proc/meminfo)"
if (( mem_gb < 100 )); then
  echo "NOTE: Linux sees ${mem_gb} GB, so the BIOS still keeps a big slice for the GPU."
  echo "      Set UMA Frame buffer Size to 512M in the BIOS (see the README)."
else
  echo "Linux sees ${mem_gb} GB: the BIOS GPU slice is already small. Good."
fi

# ---- 4. No sleep ------------------------------------------------------------------------------
step "4. No sleep or hibernate"
systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target suspend-then-hibernate.target

# ---- 5. Updates and tools ---------------------------------------------------------------------
step "5. Updates (newest kernel) and tools"
wait_for_apt
"${APT[@]}" full-upgrade
wait_for_apt
"${APT[@]}" install python3.12-venv python3-pip git curl ca-certificates tmux build-essential pciutils \
  vulkan-tools mesa-vulkan-drivers libvulkan1 nvtop
newest="$({ dpkg-query -W -f='${db:Status-Abbrev} ${Version}\n' 'linux-image-[0-9]*-generic' 2>/dev/null || true; } \
  | awk '$1 == "ii" {print $2}' | sort -V | tail -n 1)"
if [[ -n "$newest" ]] && dpkg --compare-versions "$newest" ge "$AMD_MIN_HWE_KERNEL"; then
  echo "Newest kernel installed: $newest (AMD's minimum for this chip: $AMD_MIN_HWE_KERNEL). Good."
else
  echo "WARNING: the newest kernel installed is ${newest:-unknown}; AMD needs $AMD_MIN_HWE_KERNEL or newer."
fi

# ---- 6. ROCm 7.2.1 ----------------------------------------------------------------------------
step "6. AMD ROCm 7.2.1 (AMD's installer, inbox driver)"
if [[ "$(dpkg-query -W -f='${Status}' amdgpu-install 2>/dev/null || true)" != "install ok installed" ]]; then
  curl -fL --retry 3 -o "$WORK/$ROCM_DEB" "$ROCM_URL"
  wait_for_apt
  "${APT[@]}" install "$WORK/$ROCM_DEB"
fi
apt_update   # reads AMD's package lists, which the amdgpu-install package just added
wait_for_apt
amdgpu-install -y --usecase=rocm --no-dkms
if [[ "$(dpkg-query -W -f='${Status}' amdgpu-dkms 2>/dev/null || true)" == "install ok installed" ]]; then
  echo "WARNING: amdgpu-dkms is installed; AMD says Ryzen needs the inbox driver (apt autoremove amdgpu-dkms dkms)."
fi

# ---- 7. Checks, then restart ------------------------------------------------------------------
step "7. Checks"
echo "Boot menu entries with the GPU memory options: $(grep -c 'ttm.pages_limit=29360128' /boot/grub/grub.cfg || true)"
echo "This computer's addresses: $(hostname -I)"
echo "The restart turns on the new kernel, the GPU memory options and the new groups."
trap - ERR
step "All done. Restarting in 60 seconds (Ctrl+C stops the restart)."
sleep 1
copy_log
sleep 59
systemctl reboot
