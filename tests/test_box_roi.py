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

from box_roi_backtest import finish_umabans, _norm_combo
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


if __name__ == "__main__":
    unittest.main()
