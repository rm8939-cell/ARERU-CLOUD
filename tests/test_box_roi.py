"""Track B: 払戻パースと BOX 的中判定の単体テスト。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from box_roi_backtest import (
    finish_umabans,
    _norm_combo,
    eval_wide_box,
    _score_gap12,
)
from netkeiba_client import _parse_payout_tables


class PayoutParseTests(unittest.TestCase):
    def test_parse_umaren_sanren(self):
        html = """
        <table class="Payout_Detail_Table">
          <tr><th>馬連</th>
            <td class="Result"><ul><li>3</li><li>7</li></ul></td>
            <td class="Payout">1,270円</td>
            <td class="Ninki">4</td></tr>
          <tr><th>三連複</th>
            <td class="Result"><ul><li>3</li><li>7</li><li>11</li></ul></td>
            <td class="Payout">6,200円</td>
            <td class="Ninki">20</td></tr>
        </table>
        """
        pays = _parse_payout_tables(BeautifulSoup(html, "lxml"))
        um = [p for p in pays if p["bet_type"] == "馬連"][0]
        tr = [p for p in pays if p["bet_type"] == "三連複"][0]
        self.assertEqual(um["combination"], "3-7")
        self.assertEqual(um["payout"], 1270)
        self.assertEqual(tr["combination"], "3-7-11")
        self.assertEqual(tr["payout"], 6200)


class FinishComboTests(unittest.TestCase):
    def test_dedupes_duplicate_umaban(self):
        g = pd.DataFrame({
            "着順": [1, 2, 2, 3],
            "馬番": [2, 1, 1, 5],
        })
        fin = finish_umabans(g, 2)
        self.assertEqual(fin, [2, 1])
        self.assertEqual(_norm_combo("2-1", 2), "1-2")


class WideBoxTests(unittest.TestCase):
    def test_sums_multiple_wide_pairs(self):
        scores = pd.DataFrame({
            "race_id": ["R1"] * 5,
            "日付": ["2026-01-01"] * 5,
            "馬番": [1, 2, 3, 4, 5],
            "着順": [1, 2, 3, 4, 5],
            "AREru指数": [90, 80, 70, 60, 50],
            "人気": [1, 2, 3, 4, 5],
            "単勝オッズ": [2.0, 4.0, 6.0, 10.0, 20.0],
        })
        payouts = pd.DataFrame({
            "race_id": ["R1", "R1", "R1"],
            "bet_type": ["ワイド", "ワイド", "ワイド"],
            "combination": ["1-2", "1-3", "2-3"],
            "payout": [200, 300, 400],
            "ninki": [1, 2, 3],
        })
        r = eval_wide_box(scores, payouts, top_n=3, select_col="AREru指数")
        self.assertEqual(r["races"], 1)
        self.assertEqual(r["hits"], 1)
        self.assertEqual(r["payout"], 900)  # all 3 pairs hit
        self.assertEqual(r["investment"], 300)

    def test_score_gap12(self):
        g = pd.DataFrame({"AREru指数": [12.0, 5.0, 4.0]})
        self.assertEqual(_score_gap12(g), 7.0)


if __name__ == "__main__":
    unittest.main()
