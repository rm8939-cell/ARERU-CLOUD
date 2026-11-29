"""予想画面はレース一覧から入り、買いのレースだけ印を出す。"""
from __future__ import annotations

import re

from netkeiba_client import parse_race_list_cards
from web_app import app


_LIST_HTML = """
<a href="../race/result.html?race_id=202605050801&rf=race_list">
  <span class="ItemTitle">2歳未勝利</span>
  <span class="RaceList_ItemLong Dart">ダ1600m</span>
  <span class="RaceList_Itemnumber">16頭</span>
  <span class="RaceList_Itemtime">09:31</span>
</a>
<a href="../race/movie.html?race_id=202605050801&rf=race_list"></a>
<a href="../race/result.html?race_id=202605050812&rf=race_list">
  <span class="ItemTitle">ジャパンC</span>
  <span class="Icon_GradeType Icon_GradeType1"></span>
  <span class="RaceList_ItemLong Turf">芝2400m</span>
</a>
<a href="../race/result.html?race_id=202605050809&rf=race_list">
  <span class="ItemTitle">カトレアS</span>
  <span class="Icon_GradeType Icon_GradeType5"></span>
</a>
<a href="../race/result.html?race_id=202605050810&rf=race_list">
  <span class="ItemTitle">オリエンタル</span>
  <span class="Icon_GradeType Icon_GradeType13"></span>
</a>
"""


def test_parse_race_list_cards_keeps_name_not_post_time():
    cards = parse_race_list_cards(_LIST_HTML)
    assert cards["202605050801"]["name"] == "2歳未勝利"
    assert cards["202605050801"]["surface"] == "ダート"
    assert cards["202605050801"]["distance"] == "1600"
    assert cards["202605050801"]["heads"] == "16"
    assert "09:31" not in cards["202605050801"].values()
    assert cards["202605050812"]["name"] == "ジャパンC"
    assert cards["202605050812"]["grade"] == "GⅠ"
    assert cards["202605050812"]["surface"] == "芝"
    assert cards["202605050809"]["grade"] == ""
    assert cards["202605050810"]["grade"] == ""


def test_predict_opens_on_race_list_with_buy_badge(monkeypatch):
    def _cards(day, source="jra"):
        assert source == "jra"
        return {
            "202605050801": {
                "name": "2歳未勝利",
                "surface": "ダート",
                "distance": "1600",
                "heads": "16",
                "grade": "",
            },
            "202605050812": {
                "name": "ジャパンC",
                "surface": "芝",
                "distance": "2400",
                "heads": "18",
                "grade": "GⅠ",
            },
        }

    monkeypatch.setattr("netkeiba_client.cached_race_list_cards", _cards)
    client = app.test_client()
    res = client.get('/?source=jra&mode=predict&date=2026-11-29&history=1&venue=東京')
    assert res.status_code == 200
    html = res.data.decode('utf-8', 'replace')
    nav = re.search(r'<nav class="fx-racelist".*?</nav>', html, re.S)
    assert nav
    block = nav.group(0)
    assert '2歳未勝利' in block
    assert 'ダート' in block
    assert '1600m' in block
    assert '09:' not in block
    assert '見送り' not in block
    assert '>買い<' in block
    assert 'data-open-race="race-' in block
    assert 'data-fx-back-list' in html
    body = re.search(r'<body[^>]*>', html)
    assert body and 'race-open' not in body.group(0)
    assert 'showRace(start' not in html
    rows = re.findall(r'class="fx-rrow(?: is-buy)?"', block)
    assert len(rows) >= 8
    buys = block.count('fx-rrow is-buy')
    assert buys >= 1
    assert f'買い {buys} /' in block
