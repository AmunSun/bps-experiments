"""Keep all generated data outside the archived records."""

import os
from pathlib import Path

ROOT = Path(
    os.environ.get("TRBPS_OUTPUT", Path(__file__).resolve().parents[1] / "output" / "manual")
)
ROOT.mkdir(parents=True, exist_ok=True)
