"""Output directory shared by the calculation scripts."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("SIMPCORR_OUTPUT", ROOT / "generated"))
DATA.mkdir(parents=True, exist_ok=True)
