"""Make the serving modules importable when a benchmark is launched as a script."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
