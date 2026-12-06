"""予測改善の回帰テスト。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from areru_engine import (
    DEFAULT_WEIGHTS,
    _optimize_ticket,
    build_predictions,
    parse_date,
    race_confidence,
)


class WeightTests(unittest.TestCase):
    def test_performance_heavy_defaults(self):
        self.assertGreater(DEFAULT_WEIGHTS["performance"], DEFAULT_WEIGHTS["upset"])
        self.assertGreater(DEFAULT_WEIGHTS["consistency"], DEFAULT_WEIGHTS["value"])
        self.assertAlmostEqual(sum(DEFAULT_WEIGHTS.values()), 1.0, places=6)


class ConfidenceTests(unittest.TestCase):
    def test_calm_clear_race_scores_higher(self):
        calm = race_confidence(60, 15, 40, 12, 6)
        storm = race_confidence(60, 5, 85, 4, 1)
        self.assertGreater(calm, storm)


class TicketCompressTests(unittest.TestCase):
    def test_low_prob_skipped(self):
        g = pd.DataFrame({"馬名": ["A", "B", "C"]})
        plan = _optimize_ticket("ワイド", [(3.0, (0, 1))], g, 2)
        self.assertEqual(plan["買い目"], [])


class HistoricalLiftTests(unittest.TestCase):
    """過去4日で S 本命の3着内率が全体平均以上であること。"""

    @classmethod
    def setUpClass(cls):
        data = ROOT / "data"
        runners = data / "runners.csv"
        history = data / "all_history.csv"
        if not runners.exists() or not history.exists():
            raise unittest.SkipTest("runners/history missing")
        cls.r = pd.read_csv(runners)
        cls.h = pd.read_csv(history)
        dates = []
        for d in sorted(parse_date(cls.r["日付"]).dropna().dt.strftime("%Y-%m-%d").unique()):
            sub = cls.r[parse_date(cls.r["日付"]).dt.strftime("%Y-%m-%d") == d]
            if pd.to_numeric(sub["実着順"], errors="coerce").notna().mean() > 0.5:
                dates.append(d)
        cls.dates = dates
        if len(cls.dates) < 2:
            raise unittest.SkipTest("not enough labeled dates")

    def test_s_rank_beats_baseline(self):
        s_hits, all_hits = [], []
        for d in self.dates:
            result, scores = build_predictions(d, self.r, self.h)
            scores = scores.copy()
            scores["実着順"] = pd.to_numeric(scores["実着順"], errors="coerce")
            for _, pr in result.iterrows():
                g = scores[scores["race_id"] == pr["race_id"]].dropna(subset=["実着順"])
                if g.empty:
                    continue
                top = g.sort_values("AREru指数", ascending=False).iloc[0]
                hit = float(top["実着順"] <= 3)
                all_hits.append(hit)
                if pr["勝負ランク"] == "S":
                    s_hits.append(hit)
        self.assertTrue(all_hits)
        if not s_hits:
            self.skipTest("no S races")
        # Sは全体より高く、かつ過半数を目安
        self.assertGreaterEqual(sum(s_hits) / len(s_hits), sum(all_hits) / len(all_hits))
        self.assertGreaterEqual(sum(s_hits) / len(s_hits), 0.5)

    def test_c_rank_recommends_skip(self):
        d = self.dates[-1]
        result, _ = build_predictions(d, self.r, self.h)
        c = result[result["勝負ランク"] == "C"]
        if c.empty:
            self.skipTest("no C")
        self.assertTrue((c["推奨券種"] == "見送り").all())


if __name__ == "__main__":
    unittest.main()
