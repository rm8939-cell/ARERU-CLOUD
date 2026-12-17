"""FAST_NAR でも履歴ネット取得を省略しない（明示フラグ時のみ）。"""
from __future__ import annotations

import os
import unittest


class TestHistCacheOnly(unittest.TestCase):
    def test_default_fast_still_fetches_history(self):
        os.environ.pop("ARERU_HIST_CACHE_ONLY", None)
        from refresh_data import _hist_cache_only

        self.assertFalse(_hist_cache_only(True))
        self.assertFalse(_hist_cache_only(False))

    def test_explicit_cache_only(self):
        os.environ["ARERU_HIST_CACHE_ONLY"] = "1"
        try:
            from refresh_data import _hist_cache_only

            self.assertTrue(_hist_cache_only(True))
            self.assertTrue(_hist_cache_only(False))
        finally:
            os.environ.pop("ARERU_HIST_CACHE_ONLY", None)


if __name__ == "__main__":
    unittest.main()
