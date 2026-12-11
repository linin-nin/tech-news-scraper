#!/usr/bin/env bash
# Install the AI Tech News Research Agent on Ubuntu (22.04+).
# Usage: sudo ./deploy/install.sh [daemon|timer]     (default: daemon)
set -euo pipefail

MODE="${1:-daemon}"
APP_DIR=/opt/news-agent
APP_USER=newsagent
SRC_DIR="$(cd "$(dirname "$0")/.." && pwd)"

if [[ $EUID -ne 0 ]]; then echo "Run with sudo." >&2; exit 1; fi
if [[ "$MODE" != "daemon" && "$MODE" != "timer" ]]; then echo "Mode must be daemon or timer" >&2; exit 1; fi

apt-get update -y
apt-get install -y python3 python3-venv python3-pip rsync

id -u "$APP_USER" >/dev/null 2>&1 || useradd --system --home "$APP_DIR" --shell /usr/sbin/nologin "$APP_USER"
mkdir -p "$APP_DIR"
rsync -a --delete --exclude '.git' --exclude '.venv' --exclude 'data' --exclude 'logs' --exclude '.env' \
  "$SRC_DIR"/ "$APP_DIR"/
mkdir -p "$APP_DIR/data" "$APP_DIR/logs"

python3 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install --upgrade pip
"$APP_DIR/.venv/bin/pip" install -r "$APP_DIR/requirements.txt"

if [[ ! -f "$APP_DIR/.env" ]]; then
  cp "$APP_DIR/.env.example" "$APP_DIR/.env"
  echo ">>> Created $APP_DIR/.env - edit it to add your Telegram and LLM credentials."
fi
chown -R "$APP_USER:$APP_USER" "$APP_DIR"
chmod 600 "$APP_DIR/.env"

cp "$APP_DIR/deploy/news-agent.service" "$APP_DIR/deploy/news-agent-run.service" "$APP_DIR/deploy/news-agent.timer" \
  /etc/systemd/system/
systemctl daemon-reload

if [[ "$MODE" == "daemon" ]]; then
  systemctl disable --now news-agent.timer 2>/dev/null || true
  systemctl enable --now news-agent.service
  echo "Installed as daemon: systemctl status news-agent"
else
  systemctl disable --now news-agent.service 2>/dev/null || true
  systemctl enable --now news-agent.timer
  echo "Installed as timer: systemctl list-timers news-agent.timer"
fi
echo "Logs: journalctl -u news-agent* -f   or   $APP_DIR/logs/news_agent.log"
