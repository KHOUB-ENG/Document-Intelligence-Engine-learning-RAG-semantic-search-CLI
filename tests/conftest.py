"""Shared pytest setup: make the `engine` package importable and provide a dummy
API key so no test ever needs to reach the network."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Presence is all that's checked at import time; the unit tests never call the API.
os.environ.setdefault("GOOGLE_API_KEY", "test-key-not-real")
