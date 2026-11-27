"""Step 3: historical coefficient means times current factor exposures."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.strategy.style_neutral_pipeline import cli

if __name__ == "__main__":
    cli("alpha")
