"""既存 NAR predictions CSV に Track B 暫定ワイドBOX4 を書き込む。"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from areru_engine import apply_nar_track_b_box

PRED = Path("data/nar/predictions_by_date")


def main() -> None:
    n_files = n_hit = 0
    for pred_path in sorted(PRED.glob("predictions_*.csv")):
        date = pred_path.name.replace("predictions_", "").replace(".csv", "")
        score_path = PRED / f"scores_{date}.csv"
        if not score_path.exists():
            continue
        preds = pd.read_csv(pred_path, encoding="utf-8-sig")
        scores = pd.read_csv(score_path, encoding="utf-8-sig")
        if preds.empty or "race_id" not in preds.columns:
            continue
        out = apply_nar_track_b_box(preds, scores)
        out.to_csv(pred_path, index=False, encoding="utf-8-sig")
        n_files += 1
        n_hit += int((out["BOX戦略"] == "ワイドBOX4").sum())
    print(f"✅ annotated files={n_files} wide_box4_hits={n_hit}")


if __name__ == "__main__":
    main()
