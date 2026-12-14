"""Convenience CLI entrypoint (works directly from repo root without PYTHONPATH setup)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from scout.cli import main

if __name__ == "__main__":
    main()
