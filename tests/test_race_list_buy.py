"""予想画面はレース一覧から入り、買い判定を横に出す。"""
from __future__ import annotations

import re

from web_app import app


def test_predict_opens_on_race_list_with_buy_badge():
    client = app.test_client()
    res = client.get('/?source=jra&mode=predict&date=2026-11-29&history=1&venue=東京')
    assert res.status_code == 200
    html = res.data.decode('utf-8', 'replace')
    assert 'class="fx-racelist"' in html
    assert 'data-open-race="race-' in html
    assert 'class="fx-rbuy"' in html
    assert '>買い<' in html
    assert '>見送り<' in html
    assert 'data-fx-back-list' in html
    body = re.search(r'<body[^>]*>', html)
    assert body and 'race-open' not in body.group(0)
    assert 'showRace(start' not in html
    rows = re.findall(r'class="fx-rrow(?: is-buy)?"', html)
    assert len(rows) >= 8
    buys = html.count('fx-rrow is-buy')
    assert buys >= 1
    assert f'買い {buys} /' in html
