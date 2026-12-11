"""Hermes Agent cron pre-run script: collect today's AI/tech news candidates.

deploy/hermes/install.sh copies this file to $HERMES_HOME/scripts/ and fills in APP_DIR.
Hermes runs it before the `ai-tech-news` job; whatever it prints is added to the job's prompt.
A non-zero exit becomes a "Script Error" block, which the skill reports as [CRON_FAILURE].
"""

import os
import sys

APP_DIR = os.environ.get("TECHNEWS_APP_DIR") or "@APP_DIR@"

if __name__ == "__main__":
    os.chdir(APP_DIR)
    sys.path.insert(0, APP_DIR)
    from main import main  # noqa: E402

    sys.exit(main(["hermes-collect"]))
