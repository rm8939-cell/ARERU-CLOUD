"""最新開催日を自動取得し、runners.csv と predictions_by_date を更新する。

score_test_data.csv への依存を廃止し、canonical な出走データは data/runners.csv。
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from areru_engine import parse_date
from netkeiba_client import NetkeibaClient

DATA = Path("data")
RUNNERS = DATA / "runners.csv"
LEGACY = DATA / "score_test_data.csv"
PRED_DIR = DATA / "predictions_by_date"
META = DATA / "refresh_meta.json"
PRED_DIR.mkdir(parents=True, exist_ok=True)

# 当日カード条件 + 近5走の着順/人気 + 詳細（時計/馬場/上がり）
_PAST_DETAIL = ("場", "レース名", "距離", "タイム", "着差", "馬場", "上り", "通過", "ペース")
RUNNER_COLS = [
    "race_id", "日付", "レース", "馬名", "馬番", "枠", "騎手", "斤量",
    "開催地", "距離", "馬場", "レース名", "単勝オッズ", "人気", "実着順",
]
for _i in range(1, 6):
    RUNNER_COLS.extend([f"着順{_i}", f"人気{_i}"])
    for _k in _PAST_DETAIL:
        RUNNER_COLS.append(f"{_k}{_i}")


def _normalize_runners(df: pd.DataFrame) -> pd.DataFrame:
    for c in RUNNER_COLS:
        if c not in df.columns:
            df[c] = ""
    df = df[RUNNER_COLS].copy()
    df["日付"] = parse_date(df["日付"]).dt.strftime("%Y-%m-%d")
    df["レース"] = pd.to_numeric(df["レース"], errors="coerce")
    # 馬番・枠は数字文字列に揃える（空は空のまま）
    for col in ("馬番", "枠"):
        ser = pd.to_numeric(df[col], errors="coerce")
        df[col] = ser.apply(lambda x: str(int(x)) if pd.notna(x) else "")
    odds = pd.to_numeric(df["単勝オッズ"], errors="coerce")
    df["単勝オッズ"] = odds.apply(lambda x: f"{float(x):.1f}" if pd.notna(x) else "")
    pop = pd.to_numeric(df["人気"], errors="coerce")
    df["人気"] = pop.apply(lambda x: str(int(x)) if pd.notna(x) else "")
    df = df.dropna(subset=["日付"])
    df = df[df["馬名"].astype(str).str.strip() != ""].reset_index(drop=True)
    return df


def load_existing_runners() -> pd.DataFrame:
    if RUNNERS.exists():
        return _normalize_runners(pd.read_csv(RUNNERS, encoding="utf-8-sig"))
    if LEGACY.exists():
        print(f"↪️  初回移行: {LEGACY} → {RUNNERS}")
        return _normalize_runners(pd.read_csv(LEGACY, encoding="utf-8-sig"))
    return pd.DataFrame(columns=RUNNER_COLS)


def available_dates(runners: pd.DataFrame) -> list[str]:
    if runners.empty:
        return []
    d = parse_date(runners["日付"]).dropna().dt.strftime("%Y-%m-%d").unique().tolist()
    return sorted(d, reverse=True)


def build_date_runners(
    client: NetkeibaClient,
    target: str,
    include_results: bool = True,
) -> pd.DataFrame:
    ymd = target.replace("-", "")
    race_ids = client.list_race_ids(ymd)
    if not race_ids:
        print(f"⚠️  {target}: レースなし")
        return pd.DataFrame(columns=RUNNER_COLS)

    rows = []
    print(f"📥 {target}: {len(race_ids)}レース取得中...")
    for i, rid in enumerate(race_ids, 1):
        entries = client.fetch_entries(rid)
        # 確定後は結果ページの人気/オッズの方が埋まりやすい
        result_detail = client.fetch_result(rid) if include_results else {"runners": []}
        result_by_name = {
            str(r.get("馬名") or "").strip(): r
            for r in (result_detail.get("runners") or [])
            if r.get("馬名")
        }
        print(
            f"  [{i}/{len(race_ids)}] {rid} 出走{len(entries)}頭 "
            f"結果{len(result_by_name)}"
        )
        for e in entries:
            hist = client.fetch_horse_history(e["horse_id"]) if e.get("horse_id") else []
            score = client.past_five_for_score(hist, target)
            rr = result_by_name.get(str(e.get("馬名") or "").strip(), {})
            finish = str(rr.get("着順") or "").strip()
            if finish and not finish.isdigit():
                finish = ""
            odds = e.get("単勝オッズ") or rr.get("単勝オッズ") or ""
            ninki = e.get("人気") or rr.get("人気") or ""
            row = {
                "race_id": rid,
                "日付": e.get("日付") or target,
                "レース": e.get("レース"),
                "馬名": e["馬名"],
                "馬番": e.get("馬番", "") or rr.get("馬番", ""),
                "枠": e.get("枠", "") or e.get("枠番", "") or rr.get("枠番", ""),
                "騎手": e.get("騎手", ""),
                "斤量": e.get("斤量", ""),
                "開催地": e.get("開催地", ""),
                "距離": e.get("距離", ""),
                "馬場": e.get("馬場", ""),
                "レース名": e.get("レース名", ""),
                "単勝オッズ": odds,
                "人気": ninki,
                "実着順": finish or "",
            }
            for k, v in score.items():
                if k == "実着順":
                    continue
                row[k] = v
            rows.append(row)
    return _normalize_runners(pd.DataFrame(rows))


def merge_runners(base: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    if new.empty:
        return base
    if base.empty:
        return new
    dates = set(parse_date(new["日付"]).dt.strftime("%Y-%m-%d"))
    keep = base[~parse_date(base["日付"]).dt.strftime("%Y-%m-%d").isin(dates)]
    return _normalize_runners(pd.concat([keep, new], ignore_index=True))


def save_runners(df: pd.DataFrame) -> None:
    df = _normalize_runners(df)
    df = df.sort_values(["日付", "レース", "馬名"]).reset_index(drop=True)
    df.to_csv(RUNNERS, index=False, encoding="utf-8-sig")
    print(f"✅ runners.csv 保存: {len(df)}行 / 開催日 {available_dates(df)}")


def write_meta(dates: list[str], updated: list[str]) -> None:
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "available_dates": dates,
        "updated_dates": updated,
        "latest": dates[0] if dates else None,
        "runners": str(RUNNERS),
    }
    META.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def generate_predictions(dates: list[str] | None = None) -> None:
    if dates:
        for d in dates:
            print(f"🔮 predictions 生成: {d}")
            subprocess.run(
                [sys.executable, "replay_predict.py", d],
                check=True,
                timeout=600,
            )
    else:
        print("🔮 predictions 全開催日生成 (--all)")
        subprocess.run(
            [sys.executable, "replay_predict.py", "--all"],
            check=True,
            timeout=1800,
        )


def latest_weekend(found: list[str]) -> list[str]:
    """最新開催日から同週末（差が2日以内）の開催日を返す。"""
    if not found:
        return []
    target = [found[0]]
    for d in found[1:]:
        delta = abs(
            (datetime.fromisoformat(found[0]) - datetime.fromisoformat(d)).days
        )
        if delta <= 2:
            target.append(d)
        else:
            break
    return sorted(set(target))


def refresh(
    dates: list[str] | None = None,
    discover: bool = True,
    latest_only: bool = False,
    lookback: int = 28,
    lookahead: int = 14,
    skip_predict: bool = False,
    migrate_only: bool = False,
) -> list[str]:
    runners = load_existing_runners()
    if migrate_only:
        save_runners(runners)
        av = available_dates(runners)
        write_meta(av, [])
        if not skip_predict:
            generate_predictions()
        return av

    client = NetkeibaClient()
    target_dates: list[str] = []
    if dates:
        target_dates = dates
    elif discover:
        found = client.discover_kaisai_dates(lookback=lookback, lookahead=lookahead)
        print(f"🗓️  自動検出開催日: {found}")
        if not found:
            raise SystemExit("開催日を検出できませんでした")
        if latest_only:
            target_dates = latest_weekend(found)
        else:
            existing = set(available_dates(runners))
            recent = found[:4]
            target_dates = sorted(set(recent) | (set(found) - existing))
    else:
        target_dates = available_dates(runners)

    print(f"🎯 更新対象: {target_dates}")
    for d in target_dates:
        built = build_date_runners(client, d, include_results=True)
        runners = merge_runners(runners, built)

    save_runners(runners)
    av = available_dates(runners)
    write_meta(av, target_dates)
    if not skip_predict:
        missing = [
            d for d in av if not (PRED_DIR / f"predictions_{d}.csv").exists()
        ]
        to_gen = sorted(set(target_dates) | set(missing))
        if to_gen:
            generate_predictions(to_gen)
    return av


def main():
    ap = argparse.ArgumentParser(
        description="ARERU P0-2: 最新開催日取得 & runners/predictions 更新"
    )
    ap.add_argument("--dates", nargs="*", help="YYYY-MM-DD を明示指定")
    ap.add_argument("--latest-only", action="store_true", help="最新開催週末だけ更新")
    ap.add_argument("--no-discover", action="store_true", help="開催日自動検出をしない")
    ap.add_argument("--skip-predict", action="store_true", help="predictions 生成をスキップ")
    ap.add_argument("--migrate-only", action="store_true", help="既存CSVの移行のみ")
    ap.add_argument("--lookback", type=int, default=28)
    ap.add_argument("--lookahead", type=int, default=14)
    ap.add_argument("--list", action="store_true", help="検出開催日を表示して終了")
    args = ap.parse_args()

    if args.list:
        client = NetkeibaClient(sleep=0.15)
        print(
            "\n".join(
                client.discover_kaisai_dates(
                    lookback=args.lookback, lookahead=args.lookahead
                )
            )
        )
        return

    av = refresh(
        dates=args.dates,
        discover=not args.no_discover,
        latest_only=args.latest_only,
        lookback=args.lookback,
        lookahead=args.lookahead,
        skip_predict=args.skip_predict,
        migrate_only=args.migrate_only,
    )
    print()
    print("=" * 50)
    print("✅ P0-2 データ更新完了")
    print("開催日:", ", ".join(av))
    print("runners:", RUNNERS)
    print("predictions:", PRED_DIR)
    print("=" * 50)


if __name__ == "__main__":
    main()
