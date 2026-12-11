#!/usr/bin/env bash
set -euo pipefail

INSTALL_DIR="/opt/gemini-gate"
BIN_SRC="${1:-./gemini-gate}"
CFG_SRC="${2:-./config.json}"

if [[ ! -f "$BIN_SRC" ]]; then
  echo "Usage: sudo $0 <path-to-gemini-gate-binary> [path-to-config.json]"
  exit 1
fi

if ! id -u gemini-gate >/dev/null 2>&1; then
  useradd --system --no-create-home --shell /usr/sbin/nologin gemini-gate
fi

mkdir -p "$INSTALL_DIR"
install -m 0755 "$BIN_SRC" "$INSTALL_DIR/gemini-gate"

if [[ -f "$CFG_SRC" && ! -f "$INSTALL_DIR/config.json" ]]; then
  install -m 0600 "$CFG_SRC" "$INSTALL_DIR/config.json"
elif [[ ! -f "$INSTALL_DIR/config.json" ]]; then
  echo "WARNING: $INSTALL_DIR/config.json does not exist yet. Copy config.example.json to $INSTALL_DIR/config.json and edit it before starting."
fi

chown -R gemini-gate:gemini-gate "$INSTALL_DIR"
install -m 0644 "$(dirname "$0")/gemini-gate.service" /etc/systemd/system/gemini-gate.service

systemctl daemon-reload
systemctl enable gemini-gate
if [[ -f "$INSTALL_DIR/config.json" ]]; then
  systemctl restart gemini-gate
  systemctl status gemini-gate --no-pager
else
  echo "Installed. After creating $INSTALL_DIR/config.json, run: sudo systemctl start gemini-gate"
fi
