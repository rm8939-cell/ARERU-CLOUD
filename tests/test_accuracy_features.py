"""精度向上: 本日条件・past_five詳細・上がりSIM の単体テスト。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from areru_engine import (
    _parse_ageru_sec,
    _parse_pass_pos,
    _parse_time_sec,
    calibrate_race_scores,
    context_features,
    detail_features,
    parse_date,
    score_runner,
    simulate_race,
    load_weights,
)
from refresh_data import RUNNER_COLS, _normalize_runners


class RunnerSchemaTests(unittest.TestCase):
    def test_runner_cols_include_today_and_detail(self):
        self.assertIn("枠", RUNNER_COLS)
        self.assertIn("騎手", RUNNER_COLS)
        self.assertIn("距離", RUNNER_COLS)
        self.assertIn("単勝オッズ", RUNNER_COLS)
        self.assertIn("上り1", RUNNER_COLS)
        self.assertIn("通過1", RUNNER_COLS)
        self.assertIn("タイム1", RUNNER_COLS)
        self.assertIn("馬場1", RUNNER_COLS)

    def test_normalize_fills_new_cols(self):
        df = _normalize_runners(pd.DataFrame([{
            "race_id": "202602011101",
            "日付": "2026-07-18",
            "レース": 1,
            "馬名": "テスト",
            "実着順": "",
            "着順1": 2,
            "人気1": 3,
        }]))
        self.assertEqual(df.loc[0, "枠"], "")
        self.assertEqual(df.loc[0, "上り1"], "")
        self.assertEqual(list(df.columns), RUNNER_COLS)


class ParseHelpersTests(unittest.TestCase):
    def test_ageru_and_pass(self):
        self.assertAlmostEqual(_parse_ageru_sec("34.8"), 34.8)
        self.assertTrue(pd.isna(_parse_ageru_sec("--")))
        self.assertAlmostEqual(_parse_pass_pos("3-4-5"), 5.0)
        self.assertAlmostEqual(_parse_pass_pos("2-2"), 2.0)

    def test_parse_time_sec(self):
        self.assertAlmostEqual(_parse_time_sec("1:33.5"), 93.5)
        self.assertAlmostEqual(_parse_time_sec("93.5"), 93.5)
        self.assertTrue(pd.isna(_parse_time_sec("--")))


class CalibrationTests(unittest.TestCase):
    def test_market_residual_can_override_favorite(self):
        g = pd.DataFrame({
            "race_id": ["r1"] * 5,
            "馬名": ["人気馬", "適性馬", "C", "D", "E"],
            "AREru指数": [52.0, 70.0, 55.0, 50.0, 48.0],
            "人気": [1, 2, 3, 4, 5],
            "単勝オッズ": [2.1, 4.5, 6.0, 8.0, 10.0],
            "距離": ["芝1600"] * 5,
            "レース名": ["未勝利"] * 5,
            # 適性馬は同距離で連対、人気馬は距離違い
            "着順1": [2, 1, 4, 5, 6],
            "着差1": ["0.3", "3/4", "1.0", "1.2", "2.0"],
            "距離1": ["ダ1400", "芝1600", "芝1600", "芝1600", "芝1600"],
            "着順2": [3, 2, 5, 6, 7],
            "着差2": ["0.5", "クビ", "1.5", "2.0", "2.5"],
            "距離2": ["ダ1400", "芝1600", "芝1600", "芝1600", "芝1600"],
            "着順3": [4, 1, 6, 7, 8],
            "着差3": ["1.0", "1/2", "2.0", "2.5", "3.0"],
            "距離3": ["ダ1700", "芝1800", "芝1600", "芝1600", "芝1600"],
            "タイム1": ["1:34.0", "1:33.5", "1:35.0", "1:35.5", "1:35.8"],
            "タイム2": ["1:34.2", "1:33.8", "1:35.1", "1:35.6", "1:35.9"],
            "タイム3": ["", "", "", "", ""],
            "理由": ["a", "b", "c", "d", "e"],
        })
        out = calibrate_race_scores(g, {
            "dist_residual": 0.25, "margin_residual": 0.0,
            "venue_residual": 0.15, "class_residual": 0.15, "speed_residual": 0.0,
        })
        self.assertIn("因子_market", out.columns)
        self.assertIn("AREru指数_raw", out.columns)
        self.assertIn("因子_dist", out.columns)
        self.assertIn("因子_venue", out.columns)
        self.assertIn("因子_class", out.columns)
        fav = float(out.loc[out["馬名"] == "人気馬", "AREru指数"].iloc[0])
        fit = float(out.loc[out["馬名"] == "適性馬", "AREru指数"].iloc[0])
        # 市場土台なので両者とも高水準。適性残差で適性馬が並ぶか上回る
        self.assertGreater(fit, fav - 3)
        self.assertTrue(out["理由"].str.contains("市場残差|適性残差").all())


class ContextTodayTests(unittest.TestCase):
    def test_prefers_today_distance(self):
        hist = pd.DataFrame([{
            "馬名": "甲",
            "年月日": "2026-07-01",
            "場": "函館",
            "レース名": "未勝利",
            "距離": "ダ1000",
            "馬場": "良",
            "頭数": 12,
            "人気": 4,
            "着順": 2,
        }, {
            "馬名": "甲",
            "年月日": "2026-06-20",
            "場": "函館",
            "レース名": "未勝利",
            "距離": "ダ1000",
            "馬場": "良",
            "頭数": 14,
            "人気": 5,
            "着順": 3,
        }, {
            "馬名": "甲",
            "年月日": "2026-06-10",
            "場": "札幌",
            "レース名": "未勝利",
            "距離": "芝1200",
            "馬場": "良",
            "頭数": 16,
            "人気": 6,
            "着順": 8,
        }])
        hist["_date"] = parse_date(hist["年月日"])
        hist["_horse"] = "甲"
        # 本日が芝1200なら芝側の適性が見える
        ctx = context_features(
            hist, "甲", pd.Timestamp("2026-07-18"),
            race_row={"距離": "芝1200", "開催地": "札幌", "馬場": "良"},
        )
        self.assertIn("本日条件で適性評価", ctx["context_reason"])


class DetailAndSimTests(unittest.TestCase):
    def test_detail_features_fast_ageru(self):
        row = {
            "上り1": "34.2", "上り2": "34.5", "上り3": "34.8",
            "着差1": "1/2", "着順1": 1,
            "馬場": "良", "馬場1": "良", "馬場2": "良",
            "着順2": 2,
        }
        adj, reasons = detail_features(row)
        self.assertGreater(adj, 0)
        self.assertTrue(any("上がり" in r for r in reasons))

    def test_simulate_uses_ageru_bias(self):
        base = {
            "race_id": ["r1", "r1"],
            "馬名": ["速", "遅"],
            "AREru指数": [55.0, 55.0],
            "因子_consistency": [60.0, 60.0],
            "上り1": ["34.0", "38.5"],
            "上り2": ["34.2", "38.2"],
            "通過1": ["6-5", "1-1"],
            "通過2": ["5-5", "1-1"],
        }
        g = pd.DataFrame(base)
        out, _ = simulate_race(g, runs=4000)
        # 同指数なら上がりが速い馬の勝率が高くなる
        win_fast = float(out.loc[out["馬名"] == "速", "SIM勝率"].iloc[0])
        win_slow = float(out.loc[out["馬名"] == "遅", "SIM勝率"].iloc[0])
        self.assertGreater(win_fast, win_slow)
        self.assertIn("SIM上がり", out.columns)

    def test_score_runner_accepts_detail_row(self):
        row = {
            "馬名": "甲",
            "着順1": 2, "人気1": 4,
            "着順2": 3, "人気2": 5,
            "着順3": 1, "人気3": 2,
            "着順4": "", "人気4": "",
            "着順5": "", "人気5": "",
            "上り1": "34.6", "上り2": "35.0", "上り3": "34.8",
            "距離": "芝1600", "開催地": "東京", "馬場": "良",
            "馬場1": "良", "馬場2": "良",
        }
        score, factors, reasons = score_runner(row, None, pd.Timestamp("2026-07-18"), load_weights())
        self.assertGreater(score, 40)
        self.assertIn("performance", factors)


if __name__ == "__main__":
    unittest.main()
