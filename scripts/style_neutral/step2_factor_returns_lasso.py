"""Independent Lasso stage 2. The original OLS script is unchanged."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.strategy.style_neutral_lasso_step2 import main

if __name__ == "__main__":
    main()
