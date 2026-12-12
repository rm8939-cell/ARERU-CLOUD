
import unittest
from netkeiba_client import NetkeibaClient, _history_date_iso
from ev_analysis import score_horse_ev

class HistoryDateTests(unittest.TestCase):
    def test_jp_date_iso(self):
        self.assertEqual(_history_date_iso("2026年11月28日"), "2026-11-28")
        self.assertEqual(_history_date_iso("2026-11-28"), "2026-11-28")

    def test_past_five_accepts_jp_dates(self):
        c = NetkeibaClient(sleep=0)
        hist = [
            {"年月日": "2026年11月28日", "着順": "1", "人気": "2"},
            {"年月日": "2026-10-01", "着順": "4", "人気": "5"},
        ]
        out = c.past_five_for_score(hist, "2026-12-13")
        self.assertEqual(out["着順1"], "1")
        self.assertEqual(out["着順2"], "4")

class EvGuardTests(unittest.TestCase):
    def test_no_history_no_fake_ev(self):
        out = score_horse_ev(5.0, 20.0, 4.0, 60.0, 50.0, 0, 50.0)
        self.assertIsNone(out["期待値"])
        self.assertEqual(out["期待値コメント"], "データ不足")

    def test_with_history_has_ev(self):
        out = score_horse_ev(5.0, 25.0, 4.0, 70.0, 60.0, 4, 55.0)
        self.assertIsNotNone(out["期待値"])
        self.assertTrue(out["期待値あり"])

if __name__ == "__main__":
    unittest.main()
