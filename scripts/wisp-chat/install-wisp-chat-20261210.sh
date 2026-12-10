#!/usr/bin/env bash
# Puts a "Wisp chat" icon on the desktop and in the app list, for the account that runs it (no sudo needed).
# The icon opens Wisp's chat page (http://127.0.0.1:9931/), or says why Wisp isn't on.
#
# Run it as the desktop account, from that account's own copy of this repository:
#   git clone https://github.com/findastra/heretic-on-strix-halo ~/heretic-on-strix-halo
#   bash ~/heretic-on-strix-halo/scripts/wisp-chat/install-wisp-chat-20261210.sh
# Never run it from a folder the model account can change, such as /var/tmp: that account could change this
# script first. The ownership check below catches that mistake; it is a guard rail, not the protection.
# To take the icon away again: run it with --remove.
# By Astra.
set -euo pipefail

name=wisp-chat-20261210
src="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
bin="$HOME/.local/bin"
apps="$HOME/.local/share/applications"
icons="$HOME/.local/share/icons"
desk="$(xdg-user-dir DESKTOP 2>/dev/null || true)"
desk="${desk:-$HOME/Desktop}"
opener="$bin/wisp-chat-open-20261210.py"
icon_file="$icons/astra-wisp-icon-20261210.png"
entry="$apps/$name.desktop"
desk_entry="$desk/$name.desktop"
# Astra Wisp's picture lives in the pets' one art source; a standard icon stands in if it can't be fetched.
icon_url="https://raw.githubusercontent.com/findastra/astras-pet-os/main/art/latest/desktop-art/astra-wisp/happy.png"
icon="internet-chat"

if [ "${1:-}" = "--remove" ]; then
  rm -f -- "$opener" "$icon_file" "$entry" "$desk_entry"
  update-desktop-database "$apps" 2>/dev/null || true
  echo "Removed the Wisp chat icon."
  exit 0
fi
if [ $# -gt 0 ]; then
  echo "Usage: bash $0 [--remove]" >&2
  exit 2
fi

# Guard rail: this folder, this script and the opener must belong to this account and nobody else may write them.
for f in "$src" "$src/install-wisp-chat-20261210.sh" "$src/wisp-chat-open-20261210.py"; do
  if [ ! -O "$f" ] || [ -n "$(find "$f" -maxdepth 0 -perm -0002)" ]; then
    echo "Refusing: $f doesn't belong to you alone. Run this from your own copy of the repository" \
      "(see the top of this script)." >&2
    exit 1
  fi
done
# The desktop file holds these paths unquoted, so allow only plain characters in them.
for p in "$opener" "$icon_file" "$desk_entry"; do
  case "$p" in
    *[!A-Za-z0-9/._-]*) echo "Refusing: $p has characters a desktop file can't hold safely." >&2; exit 1 ;;
  esac
done

mkdir -p -- "$bin" "$apps" "$icons" "$desk"
install -m 755 -- "$src/wisp-chat-open-20261210.py" "$opener"

tmp="$(mktemp)"
trap 'rm -f -- "$tmp"' EXIT
if curl -fsSL --proto '=https' --max-time 30 --max-filesize 5000000 -o "$tmp" -- "$icon_url" \
  && [ "$(head -c 8 -- "$tmp" | od -An -tx1 | tr -d ' \n')" = "89504e470d0a1a0a" ]; then
  install -m 644 -- "$tmp" "$icon_file"
  icon="$icon_file"
else
  echo "Couldn't fetch Astra Wisp's picture, so the icon is a standard one."
fi

cat > "$entry" <<EOF
[Desktop Entry]
Type=Application
Version=1.5
Name=Wisp chat
Comment=Chat with Wisp, running on this computer
Keywords=Wisp;chat;Qwen;Astra;
Exec=$opener
Icon=$icon
Terminal=false
StartupNotify=false
Categories=Utility;
EOF
chmod 755 -- "$entry"
install -m 755 -- "$entry" "$desk_entry"
update-desktop-database "$apps" 2>/dev/null || true

# The desktop starts a launcher only once it is marked trusted; check that the mark really stuck.
trusted=no
if gio set "$desk_entry" metadata::trusted true 2>/dev/null \
  && [ "$(gio info -a metadata::trusted "$desk_entry" 2>/dev/null | awk '$1 == "metadata::trusted:" {print $2}')" = "true" ]; then
  trusted=yes
fi
echo "Installed. Wisp chat is in the app list: press the Super key and type Wisp."
if [ "$trusted" = yes ]; then
  echo "It's on the desktop too: double-click Wisp chat."
else
  echo "It's on the desktop too, but not allowed to start yet: right-click Wisp chat there and choose Allow Launching."
fi
