"""Bootstrap a clearly-labelled SYNTHETIC_DEMO model.

Why this exists
---------------
The PaySim dataset is a ~470 MB download that requires a Kaggle account, so it
is not committed to this repository. This script trains the full production
pipeline on generated demo data so the API and dashboard can be exercised end
to end immediately.

What it is NOT
--------------
It is not a substitute for PaySim. Every artifact, database record and dashboard
banner produced here is tagged ``SYNTHETIC_DEMO``, and the metrics are pipeline
smoke-test numbers only. Delete ``models/`` and retrain on PaySim for results
you can report.

Usage
-----
    python scripts/bootstrap_demo.py            # 25,000 demo rows
    python scripts/bootstrap_demo.py 60000      # larger demo
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train import main as train_main  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    argv = argv or sys.argv[1:]
    rows = argv[0] if argv and argv[0].isdigit() else "25000"
    print(
        "\nSentinel AI demo bootstrap\n"
        "--------------------------\n"
        "Training on SYNTHETIC DEMO data. These metrics do not describe PaySim\n"
        "or real-world performance. For real results, download PaySim and run:\n"
        "  python -m src.train --data dataset/paysim.csv\n"
    )
    return train_main(["--synthetic", "--rows", rows])


if __name__ == "__main__":
    raise SystemExit(main())
