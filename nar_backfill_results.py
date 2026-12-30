"""NAR scores に着順を埋め、data/nar/payouts.csv を拡充する。"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from areru_engine import clean_name
from netkeiba_client import NetkeibaClient, infer_source

PRED = Path("data/nar/predictions_by_date")
PAYOUTS = Path("data/nar/payouts.csv")
PROGRESS = Path("data/nar/backfill_progress.csv")


def _load_have_payouts() -> set[str]:
    if not PAYOUTS.exists():
        return set()
    df = pd.read_csv(PAYOUTS, encoding="utf-8-sig")
    return set(df["race_id"].astype(str).unique())


def _append_payouts(rows: list[dict]) -> None:
    if not rows:
        return
    fresh = pd.DataFrame(rows)
    if PAYOUTS.exists():
        old = pd.read_csv(PAYOUTS, encoding="utf-8-sig")
        out = pd.concat([old, fresh], ignore_index=True)
    else:
        out = fresh
    out["race_id"] = out["race_id"].astype(str)
    out = out.drop_duplicates(subset=["race_id", "bet_type", "combination"], keep="last")
    out.to_csv(PAYOUTS, index=False, encoding="utf-8-sig")


def _apply_finishes(scores_path: Path, horses: list[dict], *, force: bool = False) -> int:
    """Write 実着順 from result horses. force=True overwrites existing (bogus) finishes."""
    df = pd.read_csv(scores_path, encoding="utf-8-sig")
    if "実着順" not in df.columns:
        df["実着順"] = pd.NA
    by_ban = {str(int(h["馬番"])): h["着順"] for h in horses if str(h.get("馬番", "")).isdigit()}
    by_name = {clean_name(h["馬名"]): h["着順"] for h in horses if h.get("馬名")}
    updated = 0
    finishes = []
    for _, row in df.iterrows():
        cur = row.get("実着順")
        ban = row.get("馬番")
        key = str(int(float(ban))) if pd.notna(ban) and str(ban).replace(".0", "").isdigit() else ""
        fin = by_ban.get(key)
        if fin is None:
            fin = by_name.get(clean_name(str(row.get("馬名", ""))))
        if fin is not None:
            if force or pd.isna(cur) or str(cur).strip() in ("", "nan"):
                updated += 1
                finishes.append(fin)
            else:
                finishes.append(cur)
        else:
            finishes.append(cur)
    df["実着順"] = finishes
    if updated:
        df.to_csv(scores_path, index=False, encoding="utf-8-sig")
    return updated


def _parse_combo_umabans(combo: object) -> list[int]:
    parts = str(combo).replace("–", "-").replace("—", "-").split("-")
    out: list[int] = []
    for p in parts:
        p = p.strip()
        if p.isdigit():
            out.append(int(p))
    return out


def sync_finishes_from_payouts() -> dict[str, int]:
    """払戻（馬連=1-2、三連複残り=3）から scores の実着順を書き戻す。"""
    if not PAYOUTS.exists():
        return {"files": 0, "races": 0, "rows": 0}
    pays = pd.read_csv(PAYOUTS, encoding="utf-8-sig")
    pays["race_id"] = pays["race_id"].astype(str)

    umaren: dict[str, list[int]] = {}
    for _, row in pays[pays["bet_type"].astype(str) == "馬連"].iterrows():
        bans = _parse_combo_umabans(row.get("combination"))
        if len(bans) == 2:
            umaren[str(row["race_id"])] = bans
    san: dict[str, list[int]] = {}
    for _, row in pays[pays["bet_type"].astype(str) == "三連複"].iterrows():
        bans = _parse_combo_umabans(row.get("combination"))
        if len(bans) == 3:
            san[str(row["race_id"])] = bans

    place_by_race: dict[str, dict[int, int]] = {}
    for rid in set(umaren) | set(san):
        place: dict[int, int] = {}
        top2 = umaren.get(rid)
        top3 = san.get(rid)
        if top2:
            place[top2[0]] = 1
            place[top2[1]] = 2
            if top3:
                rest = [b for b in top3 if b not in place]
                if len(rest) == 1:
                    place[rest[0]] = 3
        elif top3:
            for i, b in enumerate(top3):
                place[b] = i + 1
        if place:
            place_by_race[rid] = place

    files = races = rows = 0
    for path in sorted(PRED.glob("scores_*.csv")):
        df = pd.read_csv(path, encoding="utf-8-sig")
        if df.empty or "race_id" not in df.columns:
            continue
        if "source" in df.columns:
            mask_src = df["source"].astype(str) == "nar"
        else:
            mask_src = pd.Series(True, index=df.index)
        if "実着順" not in df.columns:
            df["実着順"] = pd.NA
        changed = False
        touched_races: set[str] = set()
        for rid, g in df[mask_src].groupby(df.loc[mask_src, "race_id"].astype(str)):
            place = place_by_race.get(str(rid))
            if not place:
                continue
            for i in g.index:
                ban_raw = df.at[i, "馬番"]
                try:
                    ban = int(float(ban_raw))
                except (TypeError, ValueError):
                    continue
                new_fin = place.get(ban, 99)
                old = df.at[i, "実着順"]
                try:
                    old_i = int(float(old)) if pd.notna(old) and str(old).strip() not in ("", "nan") else None
                except (TypeError, ValueError):
                    old_i = None
                if old_i != new_fin:
                    df.at[i, "実着順"] = new_fin
                    rows += 1
                    changed = True
                    touched_races.add(str(rid))
        if changed:
            df.to_csv(path, index=False, encoding="utf-8-sig")
            files += 1
            races += len(touched_races)
    return {"files": files, "races": races, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="最大取得レース数（0=全部）")
    ap.add_argument("--sleep", type=float, default=0.12)
    ap.add_argument("--ids-file", default="data/nar/need_result_race_ids.txt")
    ap.add_argument(
        "--force-finishes",
        action="store_true",
        help="既存の実着順があっても結果ページの着順で上書きする",
    )
    ap.add_argument(
        "--sync-from-payouts",
        action="store_true",
        help="既存 payouts の三連複から着順を同期して終了（ネット取得なし）",
    )
    args = ap.parse_args()

    if args.sync_from_payouts:
        stats = sync_finishes_from_payouts()
        print(f"✅ sync-from-payouts files={stats['files']} races={stats['races']} rows={stats['rows']}")
        return

    ids_path = Path(args.ids_file)
    if ids_path.exists():
        race_ids = [x.strip() for x in ids_path.read_text().splitlines() if x.strip()]
    else:
        race_ids = []
        for p in sorted(PRED.glob("scores_*.csv")):
            df = pd.read_csv(p, encoding="utf-8-sig")
            if "source" in df.columns:
                df = df[df["source"].astype(str) == "nar"]
            miss = df[df["実着順"].isna()]["race_id"].astype(str).unique().tolist() if "実着順" in df.columns else df["race_id"].astype(str).unique().tolist()
            race_ids.extend(miss)
        race_ids = sorted(set(race_ids))

    have = _load_have_payouts()
    done_finish = set()
    score_map: dict[str, Path] = {}
    for p in sorted(PRED.glob("scores_*.csv")):
        df = pd.read_csv(p, encoding="utf-8-sig")
        if "source" in df.columns:
            df = df[df["source"].astype(str) == "nar"]
        for rid, g in df.groupby("race_id"):
            rid = str(rid)
            score_map[rid] = p
            if "実着順" in g.columns and g["実着順"].notna().any():
                done_finish.add(rid)

    if args.force_finishes:
        # 払戻はあるが着順が偽のレースを再取得対象に含める
        todo = [r for r in race_ids if infer_source(r) == "nar"]
        todo = sorted(set(todo) | set(score_map.keys()))
        todo = [r for r in todo if infer_source(r) == "nar"]
    else:
        todo = [r for r in race_ids if infer_source(r) == "nar" and (r not in have or r not in done_finish)]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(
        f"todo={len(todo)} have_payouts={len(have)} done_finish={len(done_finish)} "
        f"force_finishes={args.force_finishes}"
    )

    client = NetkeibaClient(sleep=args.sleep)
    prog_rows = []
    pay_buf: list[dict] = []
    ok = fail = 0
    for i, rid in enumerate(todo, 1):
        try:
            detail = client.fetch_result_detail(rid, source="nar")
            horses = detail.get("horses") or []
            pays = detail.get("payouts") or []
            if not horses and not pays:
                fail += 1
                prog_rows.append({"race_id": rid, "ok": 0, "horses": 0, "payouts": 0})
            else:
                if rid in score_map and horses:
                    _apply_finishes(score_map[rid], horses, force=True)
                for p in pays:
                    pay_buf.append({
                        "race_id": rid,
                        "bet_type": p.get("bet_type"),
                        "combination": p.get("combination"),
                        "payout": p.get("payout"),
                        "ninki": p.get("ninki"),
                        "source": "nar",
                    })
                ok += 1
                prog_rows.append({"race_id": rid, "ok": 1, "horses": len(horses), "payouts": len(pays)})
        except Exception as e:
            fail += 1
            prog_rows.append({"race_id": rid, "ok": 0, "error": str(e)[:120]})
            print(f"  ! {rid}: {e}")

        if i % 25 == 0 or i == len(todo):
            _append_payouts(pay_buf)
            pay_buf = []
            pd.DataFrame(prog_rows).to_csv(PROGRESS, index=False, encoding="utf-8-sig")
            print(f"  backfill {i}/{len(todo)} ok={ok} fail={fail}")

    _append_payouts(pay_buf)
    pd.DataFrame(prog_rows).to_csv(PROGRESS, index=False, encoding="utf-8-sig")
    print(f"✅ done ok={ok} fail={fail} payouts_races={len(_load_have_payouts())}")


if __name__ == "__main__":
    main()
