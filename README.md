# AI Tech News Research Agent

An agent that every morning (08:00 Phnom Penh time) collects AI and technology news from about 20 sources, filters, de-duplicates and ranks it, writes LLM summaries, and sends a concise briefing (5–10 stories) to Telegram. It runs either inside [Hermes Agent](#running-inside-hermes-agent-recommended), which provides the model, scheduler and Telegram gateway, or on its own ([standalone mode](#standalone-mode)).

```
sources ──► collect ──► filter ──► deduplicate ──► rank (heuristic → LLM) ──► fetch article text ──► summarize (LLM) ──► Telegram
 (RSS, APIs,             recency,   URL + fuzzy      relevance, technical      robots.txt-aware          what / why /             HTML, split
  HTML pages)            keywords,  title, cross-    importance, usefulness,                              highlights /             into ≤4096-char
                         low-value  day repeats      novelty, LLM dup check                               practical use            messages
                              └──────────────────── SQLite history (articles, runs, deliveries, source health) ────────────────────┘
```

## Features

- **Multi-source collection**: official lab blogs (OpenAI, Google DeepMind, Google AI, Anthropic, Meta AI, Microsoft), NVIDIA Developer and NVIDIA blogs, PyTorch, Hugging Face blog and Daily Papers, arXiv, TechCrunch, The Verge, Ars Technica, Simon Willison, Hacker News, GitHub Trending, and new AI repositories via the GitHub API. Everything is configured in `config/sources.yaml`.
- **Filtering**: recency window, keyword relevance across the 8 categories, low-value patterns (deals, listicles, podcasts…), and keyword gating for general-tech sources (Hacker News, GitHub Trending, Ars Technica).
- **Duplicate detection**:
  - Canonical URLs: tracking parameters are stripped, and an arXiv paper and its Hugging Face Papers page count as the same item.
  - Fuzzy title matching that treats synonyms ("launches" and "unveils") as equal but keeps version numbers apart ("GPT-6" vs "GPT-5.5").
  - Clustering keeps the most authoritative source and records the others as "also reported by".
  - Comparison against the last 7 days of delivered stories.
  - An LLM check for semantic duplicates and stale repeats.
- **Ranking**:
  - A heuristic pre-score combines keywords, source authority, recency, engagement (HN points, GitHub stars, HF upvotes) and how many outlets covered the story.
  - The LLM then scores relevance, technical importance, practical usefulness and novelty, and assigns the category.
  - A per-category cap keeps the briefing diverse.
- **Summaries**: the agent fetches the full article text (respecting robots.txt), then the LLM writes "What happened / Why it matters / Technical highlights / Practical use" from that text. It is instructed not to add facts that aren't in the source.
- **Quiet days**: if nothing passes the quality bar, a short "quiet day" note is sent instead.
- **Reliability**:
  - A failing source never stops a run.
  - HTTP requests have timeouts, retries with backoff and per-host rate limiting.
  - If the LLM fails, the agent falls back to heuristic ranking and extractive summaries.
  - Telegram 429 responses are retried, and if Telegram rejects the HTML the message is resent as plain text.
  - Delivery progress is stored per message part, so a retry resumes where it stopped and never re-sends earlier parts.
  - Today's briefing is never sent twice, and a file lock stops two runs from overlapping.
  - Logs rotate automatically.

## Running inside Hermes Agent (recommended)

The agent can run inside [Hermes Agent](https://github.com/NousResearch/hermes-agent) by Nous Research. In this mode, Hermes does the reasoning, scheduling and delivery, and this project is its news data layer:

```
Hermes gateway cron (08:00 Asia/Phnom_Penh)
  └─ pre-run script ─► python main.py hermes-collect      collect → filter → dedupe → pre-rank → SQLite
       │                 prints the candidate list (ids, sources, metrics, short snippets)
       ▼
  Hermes agent run + skill "ai-tech-news-briefing"        your Hermes model picks 5–10 stories,
       │   ├─ mcp_technews_get_article(id)                 reads the full articles,
       │   └─ mcp_technews_record_briefing(ids, batch)     writes the briefing and records it
       ▼
  Hermes Telegram gateway ─► your chat
```

| | Hermes mode | Standalone mode |
|---|---|---|
| Who schedules | Hermes cron (gateway) | `schedule` daemon or systemd timer |
| Who writes summaries | your Hermes model (any provider Hermes supports) | `LLM_PROVIDER` in `.env` (Anthropic / OpenAI-compatible) |
| Who sends to Telegram | Hermes gateway | this project's Bot API client |
| Repeats avoided by | SQLite history + Hermes `--continuity` | SQLite history |
| Ask follow-ups in Telegram | yes: chat with Hermes ("any news about Llama this week?") | no |

### Install

On the server, as the user that runs Hermes:

1. Install Hermes Agent and choose a model:
   ```bash
   curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash
   ```
   ```bash
   hermes model
   ```
2. Connect Telegram to Hermes. You need the bot token from @BotFather and your numeric user id:
   ```bash
   hermes gateway setup
   ```
3. Install this project into Hermes. This creates the venv, installs the skill and the pre-run script, registers the MCP server, and creates the 08:00 cron job:
   ```bash
   git clone <this repo> ~/tech-news-scraper && cd ~/tech-news-scraper
   ```
   ```bash
   deploy/hermes/install.sh --chat-id <your Telegram chat id>
   ```
   Options: `--schedule "0 8 * * *"`, `--timezone Asia/Phnom_Penh`, `--model <model>` (pin a model for this job), `--deliver <hermes target>`, `--no-cron`. Re-running the script replaces the job instead of adding a second one.
4. Run the gateway as a service, so the job fires every morning:
   ```bash
   hermes gateway install
   ```
5. Test it now instead of waiting for 08:00:
   ```bash
   hermes cron list
   ```
   ```bash
   hermes cron run ai-tech-news
   ```

In Hermes mode `.env` needs no Telegram or LLM keys. Only `GITHUB_TOKEN` (optional, raises GitHub API limits) and the processing options apply. Do not also enable the standalone service or timer for the same chat, or you will get two briefings.

### What the pieces do

- **`hermes/scripts/ai_tech_news_collect.py`** (installed to `~/.hermes/scripts/`) runs `main.py hermes-collect`. It prints up to `CANDIDATE_POOL` pre-ranked candidates, plus the titles delivered in the last 7 days. Snippets are short and sanitised, because Hermes scans cron prompts for prompt injection. Full article text reaches the model only through the MCP tool.
- **`hermes/skills/ai-tech-news-briefing/SKILL.md`** (installed to `~/.hermes/skills/`) describes the selection criteria, the briefing format (date, overview, top 3, stories grouped by category with What happened / Why it matters / Technical highlights / Practical use / Source), the quiet-day note and the pitfalls. It doubles as the `/ai-tech-news-briefing` slash command for interactive use.
- **MCP server `technews`** (`main.py mcp`, stdio) provides these tools:

  | Tool | Purpose |
  |---|---|
  | `get_article(article_id, max_chars)` | full text of a candidate (robots.txt respected) |
  | `record_briefing(article_ids, batch_id)` | marks stories delivered, so they are never offered again; retires the batch's other candidates |
  | `search_news(query, days, limit)` | search titles and summaries |
  | `latest_briefing()` | stories in the last briefing |
  | `todays_candidates()` | everything offered in the latest batch |
  | `source_health()` | per-source last success and failures |

- If Hermes fails before calling `record_briefing`, the batch's candidates stay eligible and are offered again at the next run, so nothing is lost.

## Standalone mode

The project still runs on its own, with its own LLM client and Telegram bot, as described below.

## Quick start (local)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # then fill in TELEGRAM_* and ANTHROPIC_API_KEY
python main.py sources --check        # verify every source from your network
python main.py test-telegram          # verify the bot can message you
python main.py test-llm               # verify LLM credentials/model
python main.py run --dry-run          # full pipeline, prints the briefing, sends/stores nothing
python main.py run                    # send today's briefing
```

### Telegram setup

1. In Telegram, message **@BotFather** → `/newbot` → copy the token into `TELEGRAM_BOT_TOKEN`.
2. Send any message to your new bot, then open `https://api.telegram.org/bot<TOKEN>/getUpdates` and copy `message.chat.id` into `TELEGRAM_CHAT_ID`. For a group or channel, add the bot and use the group's or channel's id (it usually starts with `-100`). Separate multiple chats with commas.

### LLM setup

The default is Anthropic Claude (`LLM_MODEL=claude-opus-5-5`, `LLM_EFFORT=medium`) using structured JSON output. Put an API key from console.anthropic.com in `ANTHROPIC_API_KEY`. Other options:

- `LLM_PROVIDER=openai` with `OPENAI_API_KEY` and an optional `OPENAI_BASE_URL` works with any OpenAI-compatible endpoint (OpenAI, OpenRouter, Ollama, vLLM). Run `pip install openai` first.
- `LLM_PROVIDER=none` uses heuristic ranking and extractive summaries, with no LLM cost.

At the default settings a day costs two LLM calls: one ranks up to 40 candidates and one summarizes up to 10 stories. Expect roughly $0.20–0.50 a day on Opus. Set `LLM_EFFORT=low` to lower it.

## Deploying on Ubuntu

```bash
git clone <this repo> news-agent && cd news-agent
sudo ./deploy/install.sh daemon      # or: sudo ./deploy/install.sh timer
sudo nano /opt/news-agent/.env       # add credentials
sudo systemctl restart news-agent    # daemon mode only
```

`install.sh` creates a `newsagent` system user, copies the app to `/opt/news-agent`, builds a virtualenv, installs the systemd units and enables them, so the agent starts automatically after a reboot.

| Mode | How it runs | Missed run / retries |
|---|---|---|
| **daemon** (`news-agent.service`) | `main.py schedule`: APScheduler cron at `SCHEDULE_HOUR:SCHEDULE_MINUTE` in `TIMEZONE`. `Restart=always` | On start, a briefing missed within `CATCH_UP_HOURS` is sent. Every 30 min it retries failed deliveries, and re-runs a failed day within the catch-up window |
| **timer** (`news-agent.timer` + `news-agent-run.service`) | systemd runs `main.py run` at 08:00 Asia/Phnom_Penh | `Persistent=true` runs a missed timer at boot. Half-hourly retries until 17:30 do nothing once the day is delivered |

Useful commands:

```bash
systemctl status news-agent            # daemon
systemctl list-timers news-agent.timer # timer
journalctl -u news-agent -f
sudo -u newsagent /opt/news-agent/.venv/bin/python /opt/news-agent/main.py status
```

Updating: `git pull && sudo ./deploy/install.sh <mode>` keeps your `.env`, database and logs.

## CLI

| Command | Purpose |
|---|---|
| `run [--dry-run] [--force] [--no-llm] [--print] [--html]` | One full run. `--force` re-sends today's briefing; `--dry-run` prints the briefing without sending or storing anything |
| `schedule` | Daemon mode |
| `resume` | Retry unfinished deliveries for today |
| `sources [--check]` | List sources and their health; `--check` fetches each one now |
| `test-telegram` / `test-llm` | Connectivity checks |
| `status` | Recent runs, deliveries and failing sources |
| `search <text>` | Search stored article titles |
| `hermes-collect` | Hermes mode: collect and print today's candidates (the cron pre-run script calls this) |
| `mcp` | Hermes mode: run the `technews` MCP server on stdio |

## Configuration

All settings are environment variables; see `.env.example`. The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `SCHEDULE_HOUR` / `SCHEDULE_MINUTE` / `TIMEZONE` | `8` / `0` / `Asia/Phnom_Penh` | Briefing time |
| `LOOKBACK_HOURS` | `30` | Ignore items older than this |
| `MAX_STORIES` | `10` | Upper bound per briefing |
| `MIN_PRIORITY_SCORE` | `55` | Quality bar (0–100). Raise it for fewer, stronger stories |
| `MAX_PER_CATEGORY` | `4` | Keeps the briefing diverse |
| `CANDIDATE_POOL` | `40` | How many pre-ranked items the LLM evaluates |
| `FETCH_ARTICLE_CONTENT` / `USE_PLAYWRIGHT` | `true` / `false` | Full-text fetch, and the optional headless browser |
| `RESPECT_ROBOTS` | `true` | Obey robots.txt for HTML page fetches |
| `GITHUB_TOKEN` | empty | Higher GitHub API rate limit |

### Adding or changing sources

Edit `config/sources.yaml`. The supported `type`s are:

- `rss`: also handles Atom feeds and the arXiv API.
- `hackernews`
- `github_search`
- `github_trending`
- `huggingface_papers`
- `html_links`: for sites without a feed. It picks up new article links that match `link_pattern`. On the first crawl, the existing links are recorded as a baseline and not announced.

Each source takes a `weight` from 0.5 to 2.0 for authority, plus optional `category_hint`, `require_keywords` and `max_items`.

## How duplicates and repeats are prevented

- **Articles**: every collected URL is stored under a canonical key. Items evaluated in a completed run are marked `processed`, so they are never re-ranked; items that were sent are marked `delivered`. Items from a run that failed before delivery stay `new` and are reconsidered on the next run.
- **Deliveries**: there is one record per (date, chat) holding the rendered message parts and how many were sent. A retry resumes from the first unsent part. A run never regenerates a briefing for a chat that already received today's.

## Project layout

```
main.py                    CLI entry point
config/sources.yaml        news sources
news_agent/
  config.py                settings from env/.env
  source_manager.py        source config + collectors (RSS, HN, GitHub, HF, HTML)
  http_client.py           timeouts, retries, per-host rate limit, robots.txt
  scraper.py               article full-text extraction (optional Playwright)
  news_filter.py           recency / relevance / low-value filtering, keyword categories
  deduplicator.py          canonical URLs, fuzzy titles, clustering, cross-day repeats
  news_ranker.py           heuristic score, LLM assessment, selection
  ai_summarizer.py         LLM summaries + overview + top 3 (extractive fallback)
  llm.py                   LLM providers (Anthropic, OpenAI-compatible, none)
  telegram_bot.py          HTML formatting, message splitting, Bot API client
  scheduler.py             APScheduler daemon, catch-up and retry jobs
  database.py              SQLAlchemy models + repository (SQLite)
  pipeline.py              orchestration, delivery tracking, run lock
  hermes_bridge.py         Hermes mode: candidate batches, delivery recording, tool backends
  mcp_server.py            Hermes mode: MCP server (stdio)
hermes/skills/             Hermes skill: ai-tech-news-briefing
hermes/scripts/            Hermes cron pre-run script template
deploy/hermes/install.sh   installs skill, script, MCP server and cron job into Hermes
deploy/                    systemd units + install script (standalone mode)
tests/                     pytest suite (offline; mocked HTTP, Telegram and LLM)
```

## Testing

```bash
pytest -q
```

The suite runs offline and covers:

- every collector type against realistic payloads
- retries and robots.txt handling
- filtering, deduplication and ranking, including LLM duplicate marking and LLM-outage fallback
- the Anthropic request shape and its refusal, truncation and auth-error handling
- Telegram formatting, escaping and splitting, plus 429/5xx retries, the HTML-to-plain-text fallback and permanent errors
- end-to-end runs:
  - first run, same-day re-run (no re-send) and next day (only new items)
  - Telegram outage then resume, and resuming a partly sent briefing
  - quiet day, dry run, `--force`, an overlapping run, and every source down
- the 08:00 Phnom Penh schedule and the catch-up rules

## Extending

The modules are small and independent. These planned features have hooks in place:

- **Telegram commands** (`/latest`, `/search`, `/sources`): `Database.search_articles` and `SourceManager` already provide the data. Add a polling loop around `TelegramClient`.
- **Web dashboard**: read the `articles`, `runs` and `deliveries` tables. Each delivered story keeps its summary in `summary_json`.
- **Breaking-news alerts**: run the pipeline every hour with a high `MIN_PRIORITY_SCORE` and a separate delivery key.
- **Weekly trend report**: aggregate delivered articles by category over 7 days and summarize them with `llm.complete_json`.
- **More LLM providers**: implement `complete_json` in `llm.py`.
- **MCP server**: expose `search_articles` and recent briefings as MCP tools over the same SQLite database.
- **Personal topic preferences**: adjust `CATEGORY_KEYWORDS` weights or the ranking prompt in `news_ranker.py`.
