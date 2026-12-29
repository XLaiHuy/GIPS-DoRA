"""R04-R11. Full tuning, hybrid, and paired PEFT runs."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary.training import main

if __name__ == "__main__":
    main(transformers=True)
