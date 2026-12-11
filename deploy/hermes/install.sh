#!/usr/bin/env bash
# Install the AI tech news briefing into Hermes Agent (Nous Research).
#
# Run as the same user that runs Hermes, from a checkout of this repository:
#   deploy/hermes/install.sh --chat-id 123456789
#
# What it does:
#   1. creates .venv in this repository and installs the requirements;
#   2. copies the `ai-tech-news-briefing` skill to $HERMES_HOME/skills/;
#   3. installs the pre-run collection script into $HERMES_HOME/scripts/;
#   4. registers the `technews` MCP server with Hermes;
#   5. creates (or replaces) the daily cron job `ai-tech-news`, delivered to Telegram.
#
# Options:
#   --chat-id ID        Telegram chat id to deliver to (required unless --deliver is given)
#   --deliver TARGET    Any Hermes delivery target instead, e.g. telegram:-100123:17 or origin
#   --schedule CRON     Cron expression (default "0 8 * * *")
#   --timezone TZ       IANA zone for the schedule (default Asia/Phnom_Penh)
#   --model MODEL       Pin a model for this job (default: your Hermes default model)
#   --no-cron           Skip creating the cron job
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
JOB_NAME="ai-tech-news"
SKILL_NAME="ai-tech-news-briefing"
SCRIPT_NAME="ai_tech_news_collect.py"
SCHEDULE="0 8 * * *"
TIMEZONE="Asia/Phnom_Penh"
CHAT_ID=""
DELIVER=""
MODEL=""
MAKE_CRON=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --chat-id) CHAT_ID="$2"; shift 2 ;;
    --deliver) DELIVER="$2"; shift 2 ;;
    --schedule) SCHEDULE="$2"; shift 2 ;;
    --timezone) TIMEZONE="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --no-cron) MAKE_CRON=0; shift ;;
    -h|--help) sed -n 2,21p "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ $EUID -eq 0 ]]; then
  echo "Note: running as root. Run this as the same user that runs Hermes (HERMES_HOME=$HERMES_HOME)." >&2
fi
if ! command -v hermes >/dev/null 2>&1; then
  echo "The 'hermes' command was not found. Install Hermes Agent first:" >&2
  echo "  curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash" >&2
  exit 1
fi
if [[ $MAKE_CRON -eq 1 && -z "$DELIVER" ]]; then
  if [[ -z "$CHAT_ID" ]]; then
    echo "Pass --chat-id <telegram chat id> (or --deliver <target>, or --no-cron)." >&2
    exit 2
  fi
  DELIVER="telegram:${CHAT_ID}"
fi

echo "==> Python environment in $APP_DIR/.venv"
python3 -m venv "$APP_DIR/.venv"
"$APP_DIR/.venv/bin/pip" install --quiet --upgrade pip
"$APP_DIR/.venv/bin/pip" install --quiet -r "$APP_DIR/requirements.txt"
PY="$APP_DIR/.venv/bin/python"
mkdir -p "$APP_DIR/data" "$APP_DIR/logs"
[[ -f "$APP_DIR/.env" ]] || cp "$APP_DIR/.env.example" "$APP_DIR/.env"

echo "==> Skill -> $HERMES_HOME/skills/$SKILL_NAME"
mkdir -p "$HERMES_HOME/skills/$SKILL_NAME"
cp "$APP_DIR/hermes/skills/$SKILL_NAME/SKILL.md" "$HERMES_HOME/skills/$SKILL_NAME/SKILL.md"

echo "==> Pre-run script -> $HERMES_HOME/scripts/$SCRIPT_NAME"
mkdir -p "$HERMES_HOME/scripts"
sed "s|@APP_DIR@|$APP_DIR|" "$APP_DIR/hermes/scripts/$SCRIPT_NAME" > "$HERMES_HOME/scripts/$SCRIPT_NAME"

echo "==> Checking the sources (one collection pass, nothing is sent)"
"$PY" "$APP_DIR/main.py" sources --check || echo "   (some sources failed; see above; continuing)"

echo "==> MCP server 'technews'"
# Answers: overwrite if it exists, enable all tools.
printf 'y\ny\n' | hermes mcp add technews --command "$PY" --args "$APP_DIR/main.py" mcp

if [[ $MAKE_CRON -eq 1 ]]; then
  echo "==> Cron job '$JOB_NAME' ($SCHEDULE $TIMEZONE -> $DELIVER)"
  EXISTING="$("$PY" - "$HERMES_HOME/cron/jobs.json" "$JOB_NAME" <<'PYEOF'
import json, sys
try:
    data = json.load(open(sys.argv[1]))
except (OSError, ValueError):
    sys.exit(0)
jobs = data.get("jobs", []) if isinstance(data, dict) else data
for job in jobs:
    if isinstance(job, dict) and job.get("name") == sys.argv[2]:
        print(job.get("id") or job.get("job_id") or "")
PYEOF
)"
  for id in $EXISTING; do
    echo "   replacing existing job $id"
    hermes cron remove "$id" </dev/null
  done

  PROMPT="Write today's AI & tech news briefing for Telegram with the ai-tech-news-briefing skill. \
The candidate list collected by the technews pre-run script is in the Script Output. \
Verify the stories you pick with mcp_technews_get_article, record them with mcp_technews_record_briefing, \
and answer with the briefing only."

  ARGS=(cron create "$SCHEDULE" "$PROMPT"
        --name "$JOB_NAME"
        --skill "$SKILL_NAME"
        --script "$SCRIPT_NAME"
        --interpreter "$PY"
        --timezone "$TIMEZONE"
        --deliver "$DELIVER"
        --continuity
        --grace-minutes 240
        --no-wrap-response)
  [[ -n "$MODEL" ]] && ARGS+=(--model "$MODEL")
  hermes "${ARGS[@]}" </dev/null
fi

cat <<EOF

Done. Remaining steps (once):
  1. Hermes model:      hermes model            (pick provider + model, e.g. Anthropic / OpenRouter / Nous)
  2. Telegram gateway:  hermes gateway setup    (bot token from @BotFather, allowed user ids)
  3. Run the gateway as a service, so cron fires every day:
                        hermes gateway install
  4. Try it now:        hermes cron run $JOB_NAME     (the job name works in place of its ID)

Do not also run the standalone service (deploy/news-agent.service or .timer) for the same chat,
or you will get two briefings a day.
EOF
