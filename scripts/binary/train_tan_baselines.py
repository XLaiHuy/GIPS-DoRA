"""R01-R03. Lexical and from-scratch baselines."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.binary.training import main

if __name__ == "__main__":
    main(transformers=False)
