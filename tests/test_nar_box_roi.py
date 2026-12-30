"""NAR Track B: source推論と払戻URL切替の単体テスト。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from netkeiba_client import NAR_BASE, BASE, base_url, infer_source, NetkeibaClient
from nar_box_roi_backtest import overlay_finishes_from_payouts
from nar_backfill_results import _parse_combo_umabans


class NarSourceTests(unittest.TestCase):
    def test_infer_source(self):
        self.assertEqual(infer_source("202605050801"), "jra")  # 東京
        self.assertEqual(infer_source("202645121701"), "nar")  # 川崎
        self.assertEqual(infer_source("202650121701"), "nar")  # 園田
        self.assertEqual(infer_source("202630062501"), "nar")  # 門別

    def test_base_url(self):
        self.assertEqual(base_url("jra"), BASE)
        self.assertEqual(base_url("nar"), NAR_BASE)


class NarPayoutFetchTests(unittest.TestCase):
    def test_fetch_result_detail_uses_nar_host(self):
        client = NetkeibaClient(sleep=0)
        soup = mock.Mock()
        soup.select.return_value = []
        with mock.patch.object(client, "_soup", return_value=soup) as soup_fn:
            with mock.patch("netkeiba_client._parse_payout_tables", return_value=[]):
                detail = client.fetch_result_detail("202650121701")
        url = soup_fn.call_args[0][0]
        self.assertTrue(url.startswith(NAR_BASE), url)
        self.assertIn("race_id=202650121701", url)
        self.assertEqual(detail["source"], "nar")


class NarFinishOverlayTests(unittest.TestCase):
    def test_parse_combo(self):
        self.assertEqual(_parse_combo_umabans("3-7-12"), [3, 7, 12])
        self.assertEqual(_parse_combo_umabans("1-5"), [1, 5])

    def test_overlay_uses_umaren_and_sanren(self):
        scores = pd.DataFrame(
            [
                {"race_id": "202650010101", "馬番": 1, "着順": 1, "日付": "2026-01-01"},
                {"race_id": "202650010101", "馬番": 2, "着順": 2, "日付": "2026-01-01"},
                {"race_id": "202650010101", "馬番": 3, "着順": 3, "日付": "2026-01-01"},
                {"race_id": "202650010101", "馬番": 4, "着順": 4, "日付": "2026-01-01"},
            ]
        )
        payouts = pd.DataFrame(
            [
                {"race_id": "202650010101", "bet_type": "馬連", "combination": "2-4", "payout": 1000},
                {"race_id": "202650010101", "bet_type": "三連複", "combination": "2-3-4", "payout": 2000},
            ]
        )
        out = overlay_finishes_from_payouts(scores, payouts)
        by_ban = dict(zip(out["馬番"].astype(int), out["着順"].astype(int)))
        self.assertEqual(by_ban[2], 1)
        self.assertEqual(by_ban[4], 2)
        self.assertEqual(by_ban[3], 3)
        self.assertEqual(by_ban[1], 99)


if __name__ == "__main__":
    unittest.main()
