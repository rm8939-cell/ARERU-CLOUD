#!/usr/bin/env python3
"""後方互換ラッパ。実体は refetch_runners_history.py（--source nar）。"""
from __future__ import annotations

import runpy
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent / "refetch_runners_history.py"


def main() -> int:
    argv = [str(SCRIPT), "--source", "nar", *sys.argv[1:]]
    sys.argv = argv
    runpy.run_path(str(SCRIPT), run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
