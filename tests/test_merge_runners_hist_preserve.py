"""merge_runners が空の過去走で埋まった履歴を消さないこと。"""
from __future__ import annotations

import pandas as pd

from refresh_data import PAST_HIST_COLS, merge_runners, _preserve_past_hist


def _row(**kwargs):
    base = {
        "race_id": "R1",
        "日付": "2026-12-20",
        "レース": "1",
        "馬名": "テスト馬",
        "馬番": "1",
        "枠": "1",
        "騎手": "A",
        "斤量": "55",
        "実着順": "",
        "単勝オッズ": "10.0",
        "人気": "5",
        "オッズ更新日時": "",
        "source": "jra",
    }
    for i in range(1, 6):
        base[f"着順{i}"] = ""
        base[f"人気{i}"] = ""
        base[f"場{i}"] = ""
        base[f"レース名{i}"] = ""
        base[f"タイム{i}"] = ""
        base[f"着差{i}"] = ""
        base[f"馬場{i}"] = ""
    base.update(kwargs)
    return base


def test_preserve_past_hist_keeps_filled_when_new_empty():
    base = pd.DataFrame([
        _row(着順1="1", 人気1="2", 場1="中山", レース名1="未勝利"),
    ])
    new = pd.DataFrame([
        _row(単勝オッズ="8.5", 人気="3"),  # hist empty, odds updated
    ])
    out = _preserve_past_hist(base, new)
    assert str(out.iloc[0]["着順1"]) == "1"
    assert str(out.iloc[0]["単勝オッズ"]) == "8.5"


def test_merge_runners_does_not_wipe_hist():
    base = pd.DataFrame([
        _row(着順1="3", 人気1="4", 場1="阪神"),
        _row(馬名="別の馬", 馬番="2", 着順1="2", 人気1="1", 場1="京都"),
    ])
    new = pd.DataFrame([
        _row(単勝オッズ="5.0", 人気="2"),  # empty hist
        _row(馬名="別の馬", 馬番="2", 単勝オッズ="3.0", 人気="1"),
    ])
    out = merge_runners(base, new)
    by_name = out.set_index("馬名")
    assert str(by_name.loc["テスト馬", "着順1"]) == "3"
    assert str(by_name.loc["別の馬", "着順1"]) == "2"
    assert str(by_name.loc["テスト馬", "単勝オッズ"]) == "5.0"


def test_merge_runners_accepts_real_new_hist():
    base = pd.DataFrame([_row(着順1="9", 人気1="8")])
    new = pd.DataFrame([_row(着順1="1", 人気1="1", 場1="東京", 単勝オッズ="2.1")])
    out = merge_runners(base, new)
    assert str(out.iloc[0]["着順1"]) == "1"
    assert str(out.iloc[0]["場1"]) == "東京"
