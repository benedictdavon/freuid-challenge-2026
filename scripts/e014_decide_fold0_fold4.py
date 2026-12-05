from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from freuid.embeddings.e014_probe import decide_fold0_fold4


if __name__ == "__main__":
    print(decide_fold0_fold4())
