"""
run_app.py — convenience launcher.

Lets you run the tool without installing it:

    python run_app.py ingest data/raw/othello.txt
    python run_app.py ask "What is the significance of the handkerchief?"
    python run_app.py chat

(If you `pip install -e .`, you can use the `doc-intel` command directly instead.)
"""

import sys
from pathlib import Path

# Make the `engine` package importable when running from source.
SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from engine.cli import cli  # noqa: E402 — must come after the path setup above

if __name__ == "__main__":
    cli()
