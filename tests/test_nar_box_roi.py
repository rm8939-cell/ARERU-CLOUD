"""NAR Track B: source推論と払戻URL切替の単体テスト。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from netkeiba_client import NAR_BASE, BASE, base_url, infer_source, NetkeibaClient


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
    def test_fetch_payouts_uses_nar_host(self):
        client = NetkeibaClient(sleep=0)
        with mock.patch.object(client, "_soup", return_value=mock.Mock()) as soup:
            with mock.patch("netkeiba_client._parse_payout_tables", return_value=[]):
                client.fetch_payouts("202650121701")
        url = soup.call_args[0][0]
        self.assertTrue(url.startswith(NAR_BASE), url)
        self.assertIn("race_id=202650121701", url)


if __name__ == "__main__":
    unittest.main()
