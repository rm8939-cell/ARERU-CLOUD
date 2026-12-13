"""ページウォーム / keep-alive 用の裏キャッシュ。"""
from __future__ import annotations

import os
import time
import unittest

os.environ.setdefault('ARERU_SKIP_BOOT', '1')
os.environ.setdefault('ARERU_LEGACY_SCORE', '1')
os.environ.setdefault('ARERU_ENABLE_GENERATION', '0')
os.environ.setdefault('ARERU_WARM_PAGE', '1')
os.environ['ARERU_WARM_INTERVAL_SEC'] = '3600'

import web_app
from web_app import (
    app,
    _PAGE_HTML_CACHE,
    _clear_runtime_caches,
    _kick_page_warm,
    _page_warm_urls,
)


class TestPageWarm(unittest.TestCase):
    def setUp(self):
        _clear_runtime_caches()
        web_app._PAGE_WARM_RUNNING = False
        web_app._PAGE_WARM_LAST_TS = 0.0
        os.environ['ARERU_WARM_PAGE'] = '1'
        os.environ['ARERU_WARM_INTERVAL_SEC'] = '3600'

    def test_warm_urls_include_defaults(self):
        urls = _page_warm_urls()
        self.assertIn('/', urls)
        self.assertIn('/?source=jra&mode=predict', urls)
        self.assertIn('/?source=nar&mode=predict', urls)
        self.assertEqual(len(urls), len(set(urls)))

    def test_kick_page_warm_fills_html_cache(self):
        self.assertFalse(_PAGE_HTML_CACHE)
        started = _kick_page_warm(force=True)
        self.assertTrue(started)
        # 裏スレッド完了待ち
        deadline = time.time() + 90
        while time.time() < deadline:
            if web_app._PAGE_WARM_LAST_TS > 0 and not web_app._PAGE_WARM_RUNNING:
                break
            time.sleep(0.2)
        self.assertGreater(web_app._PAGE_WARM_LAST_TS, 0)
        self.assertTrue(_PAGE_HTML_CACHE)
        # 間隔内の再キックはスキップ
        self.assertFalse(_kick_page_warm(force=False))

    def test_healthz_warm_query_schedules(self):
        client = app.test_client()
        web_app._PAGE_WARM_LAST_TS = time.time()
        web_app._PAGE_WARM_RUNNING = False
        # force=False なら間隔内でスキップ
        r = client.get('/healthz')
        self.assertEqual(r.status_code, 200)
        body = r.get_json()
        self.assertTrue(body.get('ok'))
        self.assertIn('warm', body)
        self.assertFalse(body['warm']['scheduled'])
        # warm=1 は強制
        r2 = client.get('/healthz?warm=1')
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.get_json()['warm']['scheduled'])
        # スレッドを片付け
        deadline = time.time() + 90
        while time.time() < deadline and web_app._PAGE_WARM_RUNNING:
            time.sleep(0.2)


if __name__ == '__main__':
    unittest.main()
