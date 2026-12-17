#!/usr/bin/env python3
"""地方 runners の過去5走をネット再取得して埋める（指数フラット対策）。

既存の race_id / 馬名は維持し、着順1-5 など past_five 列だけ更新する。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

import pandas as pd

from areru_engine import parse_date
from netkeiba_client import NetkeibaClient
from refresh_data import RUNNERS, RUNNER_COLS, _normalize_runners, save_runners

PAST_KEYS = [
    *(f"着順{i}" for i in range(1, 6)),
    *(f"人気{i}" for i in range(1, 6)),
    *(f"場{i}" for i in range(1, 6)),
    *(f"レース名{i}" for i in range(1, 6)),
    *(f"タイム{i}" for i in range(1, 6)),
    *(f"着差{i}" for i in range(1, 6)),
    *(f"馬場{i}" for i in range(1, 6)),
]


def _hist_fill_rate(day: pd.DataFrame) -> float:
    if day.empty:
        return 0.0
    n = 0
    for _, row in day.iterrows():
        if any(str(row.get(f"着順{i}") or "").strip() not in ("", "nan", "None") for i in range(1, 6)):
            n += 1
    return n / max(len(day), 1)


def refetch_dates(dates: list[str], *, sleep: float, force: bool) -> dict:
    runners = pd.read_csv(RUNNERS, encoding="utf-8-sig", low_memory=False)
    runners["日付"] = parse_date(runners["日付"]).dt.strftime("%Y-%m-%d")
    if "source" not in runners.columns:
        raise SystemExit("runners.csv has no source column")

    client = NetkeibaClient(sleep=sleep)
    stats: dict[str, dict] = {}

    for day in dates:
        day = str(day).strip()
        mask = (runners["日付"] == day) & (runners["source"].astype(str).str.lower() == "nar")
        day_df = runners.loc[mask]
        before = _hist_fill_rate(day_df)
        print(f"[refetch] {day} nar_rows={len(day_df)} hist_before={before:.1%}", flush=True)
        if day_df.empty:
            stats[day] = {"rows": 0, "updated": 0, "before": before, "after": before}
            continue
        if before >= 0.85 and not force:
            print(f"[refetch] skip {day} (already filled)", flush=True)
            stats[day] = {"rows": len(day_df), "updated": 0, "before": before, "after": before}
            continue

        ymd = day.replace("-", "")
        try:
            race_ids = client.list_race_ids(ymd, source="nar")
        except Exception as e:
            print(f"[refetch] list fail {day}: {e}", flush=True)
            stats[day] = {"rows": len(day_df), "updated": 0, "before": before, "after": before, "error": str(e)}
            continue

        # (race_id, 馬名) -> past_five
        updates: dict[tuple[str, str], dict] = {}
        t0 = time.perf_counter()
        for i, rid in enumerate(race_ids, 1):
            try:
                entries = client.fetch_entries(rid, source="nar") or []
            except Exception as e:
                print(f"  ⚠️ entries fail {rid}: {e}", flush=True)
                continue
            for e in entries:
                name = str(e.get("馬名") or "").strip()
                hid = str(e.get("horse_id") or "").strip()
                if not name:
                    continue
                try:
                    hist = (
                        client.fetch_horse_history(hid, use_cache=True, cache_only=False)
                        if hid
                        else []
                    )
                except Exception as e_hist:
                    print(f"  ⚠️ hist fail {name}: {e_hist}", flush=True)
                    hist = []
                score = client.past_five_for_score(hist, day)
                updates[(str(rid), name)] = {k: score.get(k, "") for k in PAST_KEYS}
            if i % 5 == 0 or i == len(race_ids):
                print(
                    f"  … {day} races {i}/{len(race_ids)} mapped={len(updates)} "
                    f"sec={time.perf_counter()-t0:.0f}",
                    flush=True,
                )

        # 着順列が float64 だと文字/空を入れられず落ちる → object 化
        for k in PAST_KEYS:
            if k in runners.columns:
                runners[k] = runners[k].astype(object)

        updated = 0
        for idx in runners.index[mask]:
            rid = str(runners.at[idx, "race_id"] or "")
            name = str(runners.at[idx, "馬名"] or "").strip()
            payload = updates.get((rid, name))
            if not payload:
                continue
            for k, v in payload.items():
                if k in runners.columns:
                    runners.at[idx, k] = "" if v is None else v
            updated += 1

        after = _hist_fill_rate(runners.loc[mask])
        print(
            f"[refetch] {day} updated={updated}/{len(day_df)} "
            f"hist_after={after:.1%} sec={time.perf_counter()-t0:.0f}",
            flush=True,
        )
        stats[day] = {
            "rows": len(day_df),
            "updated": updated,
            "before": before,
            "after": after,
            "races": len(race_ids),
            "mapped": len(updates),
        }

    runners = _normalize_runners(runners)
    # 欠け列を補完
    for c in RUNNER_COLS:
        if c not in runners.columns:
            runners[c] = ""
    save_runners(runners)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dates", nargs="+", help="YYYY-MM-DD …")
    ap.add_argument("--sleep", type=float, default=0.12)
    ap.add_argument("--force", action="store_true", help="既に埋まっていても再取得")
    ap.add_argument("--predict", action="store_true", help="取得後に replay_predict")
    args = ap.parse_args()
    os.environ.setdefault("ARERU_LEGACY_SCORE", "1")
    stats = refetch_dates(args.dates, sleep=args.sleep, force=args.force)
    print("[refetch] summary", stats, flush=True)
    if args.predict:
        import subprocess

        for d in args.dates:
            print(f"[refetch] predict {d}", flush=True)
            subprocess.run(
                [sys.executable, "replay_predict.py", d],
                check=True,
                timeout=600,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
