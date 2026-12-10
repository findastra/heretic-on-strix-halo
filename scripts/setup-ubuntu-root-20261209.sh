#!/usr/bin/env bash
# setup-ubuntu-root-20261209.sh
#
# One-time setup, as root, of a Ryzen AI Max+ 395 (Strix Halo, gfx1151) box with 128 GB for the Heretic
# runs in this guide. Run it once at the box itself, right after installing Ubuntu 24.04.4 Desktop, with
# the SSH public key of the computer that will do the rest of the setup next to it:
#
#     sudo bash setup-ubuntu-root-20261209.sh [key.pub]
#
# With no key named, it uses the one .pub file in its own folder (for example on the USB stick). It takes
# the kinds of key sshd accepts: ED25519, ECDSA, or RSA with 2048 bits or more (not DSA).
# It copies itself and the key to /root/setup-ubuntu-root-20261209 and runs from there, so the stick can
# come out. To run it again later: sudo bash /root/setup-ubuntu-root-20261209/setup-ubuntu-root-20261209.sh
# Naming a key file on a later run changes the key, and the copy in /root keeps the new one.
# Once it starts changing things, everything it prints also goes to /var/log/setup-ubuntu-root-20261209.log,
# and a copy of that log goes to the new account's home so the rest of the setup can read it over SSH.
#
# What it does, in order (every step is safe to run again):
#   1. SSH server, keys only: no password logins over the network (only publickey is allowed), no root
#      login, and keys only from each account's ~/.ssh/authorized_keys. SSH is masked and stopped first
#      (a server from an earlier run too), the settings go in before the server is installed, and SSH
#      stays off through step 2. Any sshd setting it can't fully check stops the setup: a Match block,
#      an Include of another place (in any of the forms sshd accepts), or AllowUsers, AllowGroups,
#      DenyUsers or DenyGroups lists.
#   2. A standard account "wisp" (not an administrator) that can only log in with that key: its
#      authorized_keys holds exactly that key. If a "wisp" account already exists and isn't a usable
#      standard account (an administrator group, any sudo rights, or no login shell), it stops before
#      changing anything; the same checks run again once it exists and is in its groups. Its account
#      and password are set never to expire, and its home must belong to it and be writable only by it
#      (sshd ignores keys otherwise), or the setup stops. It and the account that ran sudo join the
#      render and video groups (GPU access). Only then, and only once sshd's own report of the settings
#      it will really apply (sshd -T) agrees for root, the sudo account and wisp, and says it takes the
#      key, is SSH unmasked and started. If anything fails before that, SSH stays off, even after a
#      restart, and the setup stops.
#   3. GPU memory: kernel options amdgpu.gttsize=114688 ttm.pages_limit=29360128, so the GPU can use up
#      to 112 GB of the 128 GB as shared memory. Set the BIOS UMA Frame buffer Size to 512M as well.
#   4. No sleep or hibernate, so overnight runs aren't cut off.
#   5. Updates, including the newest kernel, and the tools the runs use. AMD needs 6.17.0-19.19~24.04.2
#      or newer (or OEM 6.14.0-1018 or newer) on 24.04 for this chip; it stops if the newest kernel is
#      older. Services restart as the updates need (needrestart, automatic).
#   6. AMD ROCm 7.2.1 with AMD's own installer (its SHA-256 is pinned below) and the inbox kernel driver
#      (--no-dkms), as AMD's Ryzen guide says, then a check that 7.2.1 is what got installed. If AMD's
#      own driver package (amdgpu-dkms) is already installed, it stops before changing anything. The
#      installer's apt sources (repo.radeon.com) stay set up for ROCm updates.
#   7. Restarts the computer after 60 seconds. If any step fails, it stops there, says which, and doesn't
#      restart the computer.
#
# By Astra.

set -Eeuo pipefail

NAME=setup-ubuntu-root-20261209
LOG="/var/log/$NAME.log"
WORK="/root/$NAME"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROCM_DEB=amdgpu-install_7.2.1.70201-1_all.deb
ROCM_DEB_VERSION=7.2.1.70201-1
ROCM_DEB_SHA256=4c0338a241c15b12c14eb3aeb4012ea0d55dba681737ea8482248041a16c2afa
ROCM_URL="https://repo.radeon.com/amdgpu-install/7.2.1/ubuntu/noble/$ROCM_DEB"
GPU_ARGS="amdgpu.gttsize=114688 ttm.pages_limit=29360128"
AMD_MIN_HWE_KERNEL="6.17.0-19.19~24.04.2"
AMD_MIN_OEM_KERNEL="6.14.0-1018"
RUN_USER=wisp
SSHD_DROPIN=/etc/ssh/sshd_config.d/10-keys-only-20261209.conf
POLICY_RC=/usr/sbin/policy-rc.d
# What sshd must really apply (lines of sshd -T) to every login it is asked about: keys only, read from
# ~/.ssh/authorized_keys and nowhere else, no root.
SSHD_MUST=(
  'passwordauthentication no' 'kbdinteractiveauthentication no' 'permitrootlogin no'
  'pubkeyauthentication yes' 'authorizedkeysfile .ssh/authorized_keys' 'authorizedkeyscommand none'
  'authorizedprincipalsfile none' 'trustedusercakeys none' 'hostbasedauthentication no'
  'authenticationmethods publickey'
)

step() { printf '\n== %s  %s\n' "$(date +%H:%M:%S)" "$*"; }

copy_log() {  # written by the account itself, so nothing it controls in its home can steer a root write
  local home
  home="$(getent passwd "$RUN_USER" | cut -d: -f6)" || return 1
  [[ -n "$home" && -d "$home" ]] || return 1
  runuser -u "$RUN_USER" -- sh -c 'cd / && cat > "$1"' sh "$home/$NAME.log" < "$LOG"
}

LOGGING=0
RUN_ID=""
sync_log() {  # print the log's name, then wait until that line is in the file, so a copy is complete
  local mark="The whole log is $LOG (run $RUN_ID)." i
  echo "$mark"
  for ((i = 0; i < 100; i++)); do
    grep -qxF -- "$mark" "$LOG" 2>/dev/null && return 0
    sleep 0.1
  done
  echo "WARNING: $LOG isn't keeping up with the screen, so it may be incomplete."
  return 1
}

fail() {
  if [[ "$BASHPID" != "$$" ]]; then exit "$1"; fi   # in a subshell: the main shell reports it
  trap - ERR
  echo
  echo "STOPPED: line $2 failed (exit $1): $3"
  echo "Setup stopped here, and the computer won't restart."
  if (( LOGGING )); then
    sync_log || true
    copy_log || true
  fi
  exit "$1"
}

ssh_off() {  # stop SSH and mask it, so nothing (not even a restart) starts it until the checks pass
  local ok=0 u
  systemctl mask ssh.socket ssh.service >/dev/null 2>&1 || ok=1
  systemctl stop ssh.socket ssh.service >/dev/null 2>&1 || true
  for u in ssh.socket ssh.service; do
    if systemctl is-active --quiet "$u"; then ok=1; fi
  done
  if [[ -n "$(ss -Hltn 'sport = :22')" ]]; then ok=1; fi
  return "$ok"
}

ssh_unit=""
listening=""
ssh_on() {  # unmask, enable and start SSH, and see it listen; on any failure the caller runs ssh_off
  systemctl unmask ssh.socket ssh.service || return 1
  if systemctl cat ssh.socket >/dev/null 2>&1; then ssh_unit=ssh.socket; else ssh_unit=ssh.service; fi
  systemctl enable --now "$ssh_unit" || return 1   # on now, and after the restart
  listening="$(ss -Hltn 'sport = :22' | awk '{print $4}' | paste -sd' ' -)" || return 1
  [[ -n "$listening" ]]
}

hold_service_starts() {  # Debian's switch: while policy-rc.d answers 101, package installs start no services
  if [[ -e "$POLICY_RC" ]] && ! grep -qsF "$NAME" "$POLICY_RC"; then
    fail 1 "$LINENO" "$POLICY_RC already exists, so something else controls service starts; left as it is"
  fi
  trap 'rm -f "$POLICY_RC"' EXIT
  printf '#!/bin/sh\n# %s: no service starts while openssh-server installs\nexit 101\n' "$NAME" > "$POLICY_RC"
  chmod 755 "$POLICY_RC"
}

release_service_starts() {
  rm -f "$POLICY_RC"
  trap - EXIT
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
    if "${APT[@]}" -o APT::Update::Error-Mode=any update; then return 0; fi   # any failed download counts
    echo "apt-get update failed (try $i of 5); trying again in 20 seconds"
    sleep 20
  done
  return 1
}

check_sshd() {  # what sshd will really apply to a login as $1, from this box and from another machine
  local addr eff want algos rsa_min key_ok
  for addr in 127.0.0.1 192.0.2.10; do
    eff="$(sshd -T -C "user=$1,host=client,addr=$addr")"
    for want in "${SSHD_MUST[@]}"; do
      if ! grep -qxF -- "$want" <<<"$eff"; then
        ssh_off || true
        fail 1 "$LINENO" "sshd would not apply '$want' to $1 from $addr, so SSH is off"
      fi
    done
    if grep -qx 'gssapiauthentication yes' <<<"$eff"; then
      ssh_off || true
      fail 1 "$LINENO" "sshd would allow GSSAPI logins for $1 from $addr, so SSH is off"
    fi
    if grep -qE '^(allowusers|allowgroups|denyusers|denygroups) ' <<<"$eff"; then
      ssh_off || true
      fail 1 "$LINENO" "sshd has AllowUsers/AllowGroups/DenyUsers/DenyGroups lists this script doesn't check, so SSH is off"
    fi
    # The run account's key must be a kind sshd takes (RSA: an rsa-sha2 algorithm, and RequiredRSASize).
    algos=",$(awk '$1 == "pubkeyacceptedalgorithms" {print $2}' <<<"$eff"),"
    rsa_min="$(awk '$1 == "requiredrsasize" {print $2}' <<<"$eff")"
    key_ok=0
    if [[ "$KEY_ALGO" == ssh-rsa ]]; then
      if [[ "$algos" == *,rsa-sha2-512,* || "$algos" == *,rsa-sha2-256,* ]] && (( KEY_BITS >= ${rsa_min:-1024} )); then
        key_ok=1
      fi
    elif [[ "$algos" == *",$KEY_ALGO,"* ]]; then
      key_ok=1
    fi
    if (( ! key_ok )); then
      ssh_off || true
      fail 1 "$LINENO" "sshd wouldn't take the $KEY_ALGO key ($KEY_BITS bits) for $1 from $addr, so SSH is off"
    fi
  done
  echo "sshd, as it will really run, for $1: keys from ~/.ssh/authorized_keys only, no root login,"
  echo "and it takes the $KEY_ALGO key."
}

account_problem() {  # why $RUN_USER can't be the run account; prints nothing when it can
  local why="" g shell
  if [[ "$RUN_USER" == "${SUDO_USER:-}" ]]; then why="it is the account that ran sudo"; fi
  if (( $(id -u "$RUN_USER") < 1000 )); then why="it is a system account"; fi
  for g in sudo admin wheel lxd incus-admin docker libvirt disk; do
    if [[ " $(id -nG "$RUN_USER") " == *" $g "* ]]; then why="it is in the $g group"; fi
  done
  if [[ "$(LC_ALL=C sudo -n -l -U "$RUN_USER" 2>&1 || true)" != *"is not allowed to run sudo"* ]]; then
    why="sudo lets it run commands"
  fi
  shell="$(getent passwd "$RUN_USER" | cut -d: -f7)"
  shell="${shell:-/bin/sh}"
  if [[ "$shell" == */nologin || "$shell" == */false ]] || ! grep -qxF -- "$shell" /etc/shells; then
    why="its login shell is $shell, which can't log in"
  fi
  printf '%s\n' "$why"
}

sshd_unchecked() {  # lines sshd reads as Match or Include, except Ubuntu's own Include of its drop-in folder
  # sshd also takes "Keyword=value", "=Keyword" and quoted keywords ("Match", Ma"tch"), and a closing quote
  # ends a keyword even with no space after it. So each line is read loosely (quotes dropped, "=" read as
  # a space) and anything that then starts with match or include counts. At worst that also stops on a
  # line sshd itself would refuse. Only the exact standard Include line is let through.
  awk '
    {
      rest = $0
      gsub(/"/, "", rest)
      gsub(/=/, " ", rest)
      sub(/^[[:space:]]+/, "", rest)
      rest = tolower(rest)
      if (rest !~ /^(match|include)/) next
      if ($0 ~ /^[ \t]*[Ii][Nn][Cc][Ll][Uu][Dd][Ee][ \t]+\/etc\/ssh\/sshd_config\.d\/\*\.conf[ \t]*$/) next
      printf "%s:%d: %s\n", FILENAME, FNR, $0
    }' "$@"
}

newest_kernel() {  # newest installed kernel package of one flavor (generic or oem), in dpkg's version order
  local v best=""
  while read -r v; do
    if [[ -z "$best" ]] || dpkg --compare-versions "$v" gt "$best"; then best="$v"; fi
  done < <({ dpkg-query -W -f='${db:Status-Abbrev} ${Version}\n' "linux-image-[0-9]*-$1" 2>/dev/null || true; } \
             | awk '$1 == "ii" {print $2}')
  printf '%s\n' "$best"
}

# ---- Before changing anything -----------------------------------------------------------------
if [[ $EUID -ne 0 ]]; then
  echo "Run it with sudo:  sudo bash $0"
  exit 1
fi
trap 'fail $? $LINENO "$BASH_COMMAND"' ERR
# Read /etc/os-release in a subshell: sourcing it here would overwrite this script's own NAME
# (its NAME="Ubuntu"), and the copy in /root and the log copy would be named Ubuntu (GEEKOM, 2026-12-09).
os_field() { [[ -r /etc/os-release ]] || return 0; ( . /etc/os-release; printf '%s' "${!1:-}" ); }
OS_ID=$(os_field ID)
OS_VERSION_ID=$(os_field VERSION_ID)
OS_PRETTY_NAME=$(os_field PRETTY_NAME)
if [[ "$OS_ID" != ubuntu || "$OS_VERSION_ID" != 24.04 ]]; then
  echo "This is for Ubuntu 24.04; this computer runs ${OS_PRETTY_NAME:-something else}. Nothing changed."
  exit 1
fi
if ! grep -qi 'Ryzen AI Max' /proc/cpuinfo; then
  echo "This is for a Ryzen AI Max (Strix Halo) box; this CPU is different. Nothing changed."
  exit 1
fi
if [[ "$(dpkg-query -W -f='${Status}' amdgpu-dkms 2>/dev/null || true)" == "install ok installed" ]]; then
  echo "AMD's own kernel driver (amdgpu-dkms) is installed, but AMD says Ryzen needs Ubuntu's inbox driver."
  echo "Remove it first (sudo apt autoremove --purge amdgpu-dkms dkms), then run this again. Nothing changed."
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
# Only the kinds of key sshd here takes (no DSA), as a plain .pub line with no options in front.
key_re='^(ssh-ed25519|ecdsa-sha2-nistp(256|384|521)|sk-ssh-ed25519@openssh\.com|sk-ecdsa-sha2-nistp256@openssh\.com|ssh-rsa) [A-Za-z0-9+/]+=*( .*)?$'
if [[ ! "$KEY_LINE" =~ $key_re ]]; then
  echo "$KEY isn't a plain ED25519, ECDSA or RSA public key, the kinds this computer's SSH server takes."
  echo "Nothing changed."
  exit 1
fi
KEY_ALGO="${BASH_REMATCH[1]}"
KEY_BITS="$(ssh-keygen -l -f <(printf '%s\n' "$KEY_LINE") | awk '{print $1}')"
if [[ "$KEY_ALGO" == ssh-rsa ]] && (( KEY_BITS < 2048 )); then
  echo "$KEY is a $KEY_BITS-bit RSA key; use 2048 bits or more (or an ED25519 key). Nothing changed."
  exit 1
fi

# An existing "wisp" is reused only if it is a plain standard account (for example from an earlier run).
if id -u "$RUN_USER" >/dev/null 2>&1; then
  why="$(account_problem)"
  if [[ -n "$why" ]]; then
    echo "An account named $RUN_USER already exists, but $why, so this script won't use it."
    echo "Nothing changed. If you named your own account $RUN_USER when installing Ubuntu, that's the clash."
    exit 1
  fi
fi

# Run from a copy in $WORK, so the stick can come out. The copy always keeps the key this run uses, so a
# later run without a key file uses the newest one.
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
install -d -m 700 "$WORK"
printf '%s\n' "$KEY_LINE" > "$WORK/key.pub.new"
mv -f "$WORK/key.pub.new" "$WORK/key.pub"
if [[ "$SELF" != "$WORK/$NAME.sh" && -z "${SETUP_FROM_COPY:-}" ]]; then
  cp -f "$SELF" "$WORK/$NAME.sh"
  cd "$WORK"   # so nothing keeps the stick busy
  exec env SETUP_FROM_COPY=1 bash "$WORK/$NAME.sh" "$WORK/key.pub"
fi

# From here on, everything is logged and nothing waits for the keyboard.
: >> "$LOG"
exec > >(tee -a "$LOG") 2>&1 </dev/null
LOGGING=1
RUN_ID="$(date +%Y%m%d-%H%M%S)-$$"

step "Running from $WORK (run $RUN_ID). You can take the stick out now."
echo "Key: $(ssh-keygen -l -f <(printf '%s\n' "$KEY_LINE") | awk '{print $1, $2, $NF}')"

export DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a
APT=(apt-get -y -o DPkg::Lock::Timeout=900 -o Dpkg::Options::=--force-confdef -o Dpkg::Options::=--force-confold)

# ---- 1. SSH server, keys only -----------------------------------------------------------------
step "1. SSH server, keys only"
# SSH is off from here to the end of step 2: it is masked and stopped first (a server from an earlier run
# too), the settings go in, the install can't start it, and it is unmasked and started only after the
# account and its key are in place and every check has passed.
if ! ssh_off; then
  fail 1 "$LINENO" "SSH is still running, or something else listens on port 22, after stopping it"
fi
mkdir -p /etc/ssh/sshd_config.d
cat > "$SSHD_DROPIN" <<'EOF'
# setup-ubuntu-root-20261209.sh: SSH logins with keys only, from ~/.ssh/authorized_keys only.
PasswordAuthentication no
KbdInteractiveAuthentication no
PermitRootLogin no
PubkeyAuthentication yes
AuthorizedKeysFile .ssh/authorized_keys
AuthorizedPrincipalsFile none
TrustedUserCAKeys none
HostbasedAuthentication no
GSSAPIAuthentication no
AuthenticationMethods publickey
EOF
apt_update
wait_for_apt
hold_service_starts
"${APT[@]}" install openssh-server
release_service_starts
install -d -m 0755 /run/sshd   # sshd -t and -T need it, and it only exists once sshd has run
if ! sshd -t; then
  ssh_off || true
  fail 1 "$LINENO" "sshd's settings don't parse, so SSH is off"
fi
# The checks below can only vouch for what they can see: Match blocks can change settings for some
# connections, and an Include of anywhere but Ubuntu's own drop-in folder can hide one. Either stops it.
if ! unchecked="$(sshd_unchecked /etc/ssh/sshd_config /etc/ssh/sshd_config.d/*.conf)"; then
  ssh_off || true
  fail 1 "$LINENO" "sshd's settings files couldn't all be read, so SSH is off"
fi
if [[ -n "$unchecked" ]]; then
  printf '%s\n' "$unchecked"
  ssh_off || true
  fail 1 "$LINENO" "sshd's settings have Match blocks or other Includes (listed above) this script can't check, so SSH is off"
fi
check_sshd root
if [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != root ]]; then check_sshd "$SUDO_USER"; fi
echo "SSH stays off until the $RUN_USER account and its key are ready (step 2)."

# ---- 2. The run account: standard user, key only ----------------------------------------------
step "2. Account $RUN_USER: standard user, logs in with the key only; then SSH on"
if ! id -u "$RUN_USER" >/dev/null 2>&1; then
  useradd --create-home --shell /bin/bash --comment "Heretic runs" "$RUN_USER"
fi
usermod --password '*' "$RUN_USER"   # no password at all: the key is the only way in
# An expired account, or a password that "must be changed", would refuse even a key login.
chage --lastday "$(date +%F)" --maxdays -1 --inactive -1 --expiredate -1 "$RUN_USER"
usermod -aG render,video "$RUN_USER"
# The same checks as for an existing account, now that it exists and is in its groups: a sudoers rule for
# all users, or for render or video, would show up here.
why="$(account_problem)"
if [[ -n "$why" ]]; then
  fail 1 "$LINENO" "$RUN_USER can't be the run account: $why"
fi
home="$(getent passwd "$RUN_USER" | cut -d: -f6)"
# sshd only reads keys under a home that belongs to the account (or root) and that no one else can write.
if [[ ! -d "$home" ]]; then
  fail 1 "$LINENO" "$RUN_USER's home folder $home doesn't exist"
fi
home_owner="$(stat -c %u "$home")"
home_mode="$(stat -c %a "$home")"
if [[ "$home_owner" != "$(id -u "$RUN_USER")" && "$home_owner" != 0 ]] || (( 8#$home_mode & 8#022 )); then
  fail 1 "$LINENO" "$home (owner uid $home_owner, mode $home_mode) must belong to $RUN_USER and be writable only by it, or sshd won't use its key"
fi
# The account writes its own key file, never root: after a first run the account owns ~/.ssh, and a
# root write there could be steered through a link it planted into a system file.
runuser -u "$RUN_USER" -- sh -c '
  set -e
  cd /
  umask 077
  mkdir -p "$1"
  chmod 700 "$1"
  tmp="$(mktemp "$1/authorized_keys.XXXXXX")"
  printf "%s\n" "$2" > "$tmp"
  chmod 600 "$tmp"
  mv -fT -- "$tmp" "$1/authorized_keys"   # -T: replace that exact file, or fail (never move into a folder)
' sh "$home/.ssh" "$KEY_LINE"
echo "$home/.ssh/authorized_keys holds exactly this one key, and sshd reads keys from no other file."
if [[ -n "${SUDO_USER:-}" && "$SUDO_USER" != root ]]; then
  usermod -aG render,video "$SUDO_USER"
fi
echo "$RUN_USER is in: $(id -nG "$RUN_USER")"
check_sshd "$RUN_USER"
# Everything SSH depends on is in place and checked: now it may run. If any part of starting it fails,
# it is stopped and masked again.
if ! ssh_on; then
  ssh_off || true
  fail 1 "$LINENO" "SSH couldn't be started${ssh_unit:+ ($ssh_unit)}, or nothing listens on port 22, so SSH is off"
fi
echo "SSH on ($ssh_unit), listening on: $listening"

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
generic="$(newest_kernel generic)"
oem="$(newest_kernel oem)"
if [[ -n "$generic" ]] && dpkg --compare-versions "$generic" ge "$AMD_MIN_HWE_KERNEL"; then
  echo "Newest kernel installed: $generic (AMD's minimum for this chip: $AMD_MIN_HWE_KERNEL). Good."
elif [[ -n "$oem" ]] && dpkg --compare-versions "$oem" ge "$AMD_MIN_OEM_KERNEL"; then
  echo "Newest OEM kernel installed: $oem (AMD's minimum for this chip: $AMD_MIN_OEM_KERNEL). Good."
else
  fail 1 "$LINENO" "the newest kernel installed is ${generic:-none}${oem:+, OEM $oem}; AMD needs $AMD_MIN_HWE_KERNEL or newer"
fi

# ---- 6. ROCm 7.2.1 ----------------------------------------------------------------------------
step "6. AMD ROCm 7.2.1 (AMD's installer, inbox driver)"
if [[ "$(dpkg-query -W -f='${Status} ${Version}' amdgpu-install 2>/dev/null || true)" != "install ok installed $ROCM_DEB_VERSION" ]]; then
  curl -fL --retry 3 -o "$WORK/$ROCM_DEB.part" "$ROCM_URL"
  if ! echo "$ROCM_DEB_SHA256  $WORK/$ROCM_DEB.part" | sha256sum -c --status -; then
    rm -f "$WORK/$ROCM_DEB.part"
    fail 1 "$LINENO" "$ROCM_DEB from repo.radeon.com doesn't match the SHA-256 pinned in this script"
  fi
  mv -f "$WORK/$ROCM_DEB.part" "$WORK/$ROCM_DEB"
  echo "$ROCM_DEB matches its pinned SHA-256."
  wait_for_apt
  "${APT[@]}" install --allow-downgrades "$WORK/$ROCM_DEB"
fi
apt_update   # reads AMD's package lists, which the amdgpu-install package just added
wait_for_apt
amdgpu-install -y --usecase=rocm --no-dkms
rocm_version="$(dpkg-query -W -f='${Version}' rocm-core 2>/dev/null || true)"
if [[ "$rocm_version" != 7.2.1.* ]]; then
  fail 1 "$LINENO" "ROCm got installed as version ${rocm_version:-none}, not 7.2.1"
fi
echo "ROCm installed: rocm-core $rocm_version."
if [[ "$(dpkg-query -W -f='${Status}' amdgpu-dkms 2>/dev/null || true)" == "install ok installed" ]]; then
  fail 1 "$LINENO" "amdgpu-dkms got installed, but AMD says Ryzen needs the inbox driver (sudo apt autoremove --purge amdgpu-dkms dkms)"
fi

# ---- 7. Checks, then restart ------------------------------------------------------------------
step "7. Checks"
echo "Boot menu entries with the GPU memory options: $(grep -c 'ttm.pages_limit=29360128' /boot/grub/grub.cfg || true)"
echo "This computer's addresses: $(hostname -I)"
echo "The restart turns on the new kernel, the GPU memory options and the new groups."
step "All done."
if ! sync_log; then
  fail 1 "$LINENO" "the log couldn't be saved"
fi
if ! copy_log; then
  fail 1 "$LINENO" "the log couldn't be copied to $RUN_USER's home"
fi
echo "Restarting in 60 seconds (Ctrl+C stops the restart)."
sleep 60
systemctl reboot
