"""地方タブは当日へ。JRAの古い日付を持ち越さない。"""
from __future__ import annotations

import os
import re
import unittest

os.environ.setdefault('ARERU_SKIP_BOOT', '1')
os.environ.setdefault('ARERU_LEGACY_SCORE', '1')
os.environ.setdefault('ARERU_ENABLE_GENERATION', '0')
os.environ.setdefault('ARERU_WARM_PAGE', '0')

from web_app import _clear_runtime_caches, _today_jst, app


class TestNarTodayDefault(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.today = _today_jst()

    def setUp(self):
        _clear_runtime_caches()

    def test_nar_tab_link_uses_today_not_carried_date(self):
        # JRA が非開催日でも直近開催日にいる状態から、地方リンクは today=1
        res = self.client.get('/?source=jra&mode=predict')
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        self.assertIn('source=nar&mode=predict&today=1', html.replace('&amp;', '&'))
        # 地方タブに古い date= を載せない
        bad = re.findall(
            r'href="[^"]*source=nar&amp;mode=predict&amp;date=\d{4}-\d{2}-\d{2}[^"]*"',
            html,
        )
        # ナビの「地方」本体は today=1。日付ナビ等の同sourceリンクは別。
        navi = re.search(
            r'aria-label="地方競馬"[^>]*>|href="([^"]*source=nar[^"]*)"[^>]*aria-label="地方競馬"',
            html,
        )
        self.assertIsNotNone(navi)
        hrefs = re.findall(
            r'<a class="fx-navi[^"]*" href="([^"]+)"[^>]*aria-label="地方競馬"',
            html,
        )
        self.assertTrue(hrefs)
        target = hrefs[0].replace('&amp;', '&')
        self.assertIn('today=1', target)
        self.assertNotIn('date=', target)

    def test_nar_past_date_without_history_snaps_to_today(self):
        past = '2026-12-13'
        res = self.client.get(f'/?source=nar&mode=predict&date={past}')
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        # 当日へ矯正
        self.assertRegex(
            html,
            rf'<option value="{re.escape(self.today)}"[^>]*selected',
        )
        self.assertNotRegex(
            html,
            rf'<option value="{past}"[^>]*selected',
        )
        cur = re.search(r'class="fx-datecur">([^<]+)', html)
        self.assertIsNotNone(cur)
        self.assertEqual(cur.group(1).strip(), self.today)

    def test_nar_past_date_with_history_stays(self):
        past = '2026-12-13'
        res = self.client.get(f'/?source=nar&mode=predict&date={past}&history=1')
        self.assertEqual(res.status_code, 200)
        html = res.get_data(as_text=True)
        self.assertRegex(
            html,
            rf'<option value="{past}"[^>]*selected',
        )

    def test_source_tabs_predict_use_today(self):
        res = self.client.get('/?source=jra&mode=predict&date=2026-12-13&history=1')
        html = res.get_data(as_text=True)
        # source-tabs の地方
        m = re.search(
            r'<nav class="source-tabs">.*?<a[^>]*href="([^"]*source=nar[^"]*)"[^>]*>地方</a>',
            html,
            re.S,
        )
        self.assertIsNotNone(m)
        href = m.group(1).replace('&amp;', '&')
        self.assertIn('today=1', href)
        self.assertNotIn('date=', href)


if __name__ == '__main__':
    unittest.main()
