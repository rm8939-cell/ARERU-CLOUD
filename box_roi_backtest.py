"""Track B: 馬連BOX4 / 三連複BOX5 の的中・回収をオフライン評価する。

選択:
  - 指数上位 N 頭（校正後 AREru指数）
  - 人気上位 N 頭（ベンチマーク）
  - 印ピック（predictions の本命+○▲△ など、任意）

払戻は netkeiba 結果ページから取得し data/payouts.csv にキャッシュする。
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd

from areru_engine import clean_name
from netkeiba_client import NetkeibaClient

DATA = Path("data")
PRED = DATA / "predictions_by_date"
PAYOUTS = DATA / "payouts.csv"
UNIT = 100  # 1点あたり


def load_scores() -> pd.DataFrame:
    parts = []
    for p in sorted(PRED.glob("scores_*.csv")):
        parts.append(pd.read_csv(p, encoding="utf-8-sig"))
    m = pd.concat(parts, ignore_index=True)
    m["race_id"] = m["race_id"].astype(str)
    m["馬名_c"] = m["馬名"].map(clean_name)
    m["着順"] = pd.to_numeric(m["実着順"], errors="coerce")
    m["人気"] = pd.to_numeric(m["人気"], errors="coerce")
    m["AREru指数"] = pd.to_numeric(m["AREru指数"], errors="coerce")
    m["馬番"] = pd.to_numeric(m["馬番"], errors="coerce")
    m["日付"] = m["日付"].astype(str)
    # 同一レースの馬番重複を除去（履歴結合事故の防御）
    m = m.sort_values(["race_id", "馬番", "AREru指数"], ascending=[True, True, False])
    m = m.drop_duplicates(subset=["race_id", "馬番"], keep="first").reset_index(drop=True)
    return m


def load_predictions() -> pd.DataFrame:
    parts = []
    for p in sorted(PRED.glob("predictions_*.csv")):
        parts.append(pd.read_csv(p, encoding="utf-8-sig"))
    if not parts:
        return pd.DataFrame()
    pr = pd.concat(parts, ignore_index=True)
    pr["race_id"] = pr["race_id"].astype(str)
    return pr


def ensure_payouts(race_ids: list[str], force: bool = False) -> pd.DataFrame:
    existing = pd.DataFrame()
    have: set[str] = set()
    if PAYOUTS.exists() and not force:
        existing = pd.read_csv(PAYOUTS, encoding="utf-8-sig")
        existing["race_id"] = existing["race_id"].astype(str)
        have = set(existing["race_id"].unique())

    missing = [r for r in race_ids if r not in have]
    if not missing:
        return existing

    client = NetkeibaClient(sleep=0.18)
    rows = []
    for i, rid in enumerate(missing, 1):
        try:
            pays = client.fetch_payouts(rid)
        except Exception as e:
            print(f"  ! {rid}: {e}")
            pays = []
        for p in pays:
            rows.append({
                "race_id": rid,
                "bet_type": p.get("bet_type"),
                "combination": p.get("combination"),
                "payout": p.get("payout"),
                "ninki": p.get("ninki"),
            })
        if i % 20 == 0 or i == len(missing):
            print(f"  payouts {i}/{len(missing)}")

    fresh = pd.DataFrame(rows)
    out = pd.concat([existing, fresh], ignore_index=True) if len(existing) else fresh
    out.to_csv(PAYOUTS, index=False, encoding="utf-8-sig")
    print(f"✅ payouts.csv: {out['race_id'].nunique()} races / {len(out)} rows")
    return out


def _norm_combo(combo: str, k: int) -> str | None:
    nums = [int(x) for x in str(combo or "").replace("–", "-").split("-") if str(x).isdigit()]
    if len(nums) != k:
        return None
    return "-".join(str(x) for x in sorted(nums))


def payout_map(payouts: pd.DataFrame, bet_type: str, k: int) -> dict[str, int]:
    """race_id -> payout yen for winning unordered combo."""
    out: dict[str, int] = {}
    sub = payouts[payouts["bet_type"] == bet_type]
    for _, row in sub.iterrows():
        key = _norm_combo(row["combination"], k)
        if not key:
            continue
        pay = pd.to_numeric(row["payout"], errors="coerce")
        if pd.isna(pay):
            continue
        out[f"{row['race_id']}|{key}"] = int(pay)
    return out


def top_umabans(g: pd.DataFrame, col: str, n: int, ascending: bool = False) -> list[int]:
    g = g.dropna(subset=[col, "馬番", "着順"]).copy()
    if len(g) < n:
        return []
    g = g.sort_values(col, ascending=ascending)
    return [int(x) for x in g.head(n)["馬番"].tolist()]


def finish_umabans(g: pd.DataFrame, places: int) -> list[int] | None:
    g = g.dropna(subset=["着順", "馬番"]).drop_duplicates(subset=["馬番"]).copy()
    g = g.sort_values("着順").head(places)
    if len(g) < places:
        return None
    return [int(x) for x in g["馬番"].tolist()]


def eval_box(
    scores: pd.DataFrame,
    payouts: pd.DataFrame,
    *,
    bet_type: str,
    top_n: int,
    finish_n: int,
    select_col: str,
    ascending: bool = False,
    race_filter=None,
) -> dict:
    pays = payout_map(payouts, bet_type, finish_n)
    points = len(list(itertools.combinations(range(top_n), finish_n)))
    stake = points * UNIT
    races = hits = 0
    invest = payout_sum = 0
    details = []

    for rid, g in scores.groupby("race_id"):
        if race_filter is not None and not race_filter(rid, g):
            continue
        picks = top_umabans(g, select_col, top_n, ascending=ascending)
        fin = finish_umabans(g, finish_n)
        if len(picks) < top_n or fin is None:
            continue
        races += 1
        invest += stake
        fin_key = "-".join(str(x) for x in sorted(fin))
        hit = set(fin).issubset(set(picks))
        pay = pays.get(f"{rid}|{fin_key}", 0) if hit else 0
        if hit and pay > 0:
            hits += 1
            payout_sum += pay
        elif hit and pay == 0:
            # 的中だが払戻欠落 → 投資だけ計上しヒットは別カウント
            hits += 1
        details.append({
            "race_id": rid,
            "date": str(g["日付"].iloc[0]),
            "hit": int(hit),
            "payout": pay,
            "stake": stake,
            "picks": "-".join(map(str, picks)),
            "finish": fin_key,
        })

    roi = round(100 * payout_sum / max(invest, 1), 1)
    return {
        "bet_type": bet_type,
        "select": select_col,
        "top_n": top_n,
        "races": races,
        "hits": hits,
        "hit_rate_pct": round(100 * hits / max(races, 1), 1),
        "investment": invest,
        "payout": payout_sum,
        "profit": payout_sum - invest,
        "roi_pct": roi,
        "stake_per_race": stake,
        "points": points,
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-payouts", action="store_true")
    ap.add_argument("--force-fetch", action="store_true")
    ap.add_argument("--out", default="data/box_roi_report.csv")
    args = ap.parse_args()

    scores = load_scores()
    preds = load_predictions()
    race_ids = sorted(scores["race_id"].unique())
    print(f"scores races={len(race_ids)} rows={len(scores)}")

    if args.fetch_payouts or not PAYOUTS.exists():
        payouts = ensure_payouts(race_ids, force=args.force_fetch)
    else:
        payouts = pd.read_csv(PAYOUTS, encoding="utf-8-sig")
        payouts["race_id"] = payouts["race_id"].astype(str)
        print(f"payouts races={payouts['race_id'].nunique()}")

    # prediction meta for filters
    meta: dict[str, dict] = {}
    if not preds.empty:
        for _, row in preds.iterrows():
            meta[str(row["race_id"])] = row.to_dict()

    rows = []
    # 本番推奨寄りのサイズも含める（馬連BOX3 / 三連複BOX5）
    specs = [
        ("馬連", 3, 2),
        ("馬連", 4, 2),
        ("三連複", 5, 3),
    ]
    for bet, top_n, fin_n in specs:
        for select, asc, label in [
            ("AREru指数", False, "指数上位"),
            ("人気", True, "人気上位"),
        ]:
            r = eval_box(
                scores, payouts,
                bet_type=bet, top_n=top_n, finish_n=fin_n,
                select_col=select, ascending=asc,
            )
            r["method"] = label
            rows.append(r)
            print(
                f"{label} {bet}BOX{top_n}: "
                f"n={r['races']} hit={r['hit_rate_pct']}% roi={r['roi_pct']}% "
                f"P={r['payout']} I={r['investment']}"
            )

        # filters on index BOX
        filter_specs = []
        if meta:
            filter_specs.extend([
                ("Sのみ", lambda rid, g: str(meta.get(rid, {}).get("勝負ランク", "")) == "S"),
                ("S/A", lambda rid, g: str(meta.get(rid, {}).get("勝負ランク", "")) in {"S", "A"}),
                ("買い候補券種", lambda rid, g: str(meta.get(rid, {}).get(f"{bet}判定", "")) == "買い候補"),
                ("自信度>=70", lambda rid, g: float(pd.to_numeric(meta.get(rid, {}).get("自信度"), errors="coerce") or 0) >= 70),
                ("自信度>=80", lambda rid, g: float(pd.to_numeric(meta.get(rid, {}).get("自信度"), errors="coerce") or 0) >= 80),
            ])
        # index vs market disagreement: top1 differs
        def disagree(rid, g):
            g2 = g.dropna(subset=["AREru指数", "人気"])
            if len(g2) < 5:
                return False
            top_i = g2.loc[g2["AREru指数"].idxmax(), "馬名_c"]
            top_p = g2.loc[g2["人気"].idxmin(), "馬名_c"]
            return top_i != top_p

        filter_specs.append(("本命≠1人気", disagree))
        filter_specs.append(("本命=1人気", lambda rid, g: not disagree(rid, g)))

        for name, fn in filter_specs:
            r = eval_box(
                scores, payouts,
                bet_type=bet, top_n=top_n, finish_n=fin_n,
                select_col="AREru指数", ascending=False,
                race_filter=fn,
            )
            r["method"] = f"指数|{name}"
            rows.append(r)
            print(
                f"指数|{name} {bet}BOX{top_n}: n={r['races']} hit={r['hit_rate_pct']}% roi={r['roi_pct']}%"
            )

    summary = pd.DataFrame([{k: v for k, v in r.items() if k != "details"} for r in rows])
    summary.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\n✅ {args.out}")
    # top ROI with enough races
    ok = summary[summary["races"] >= 30].sort_values("roi_pct", ascending=False)
    print("\nTOP ROI (n>=30):")
    print(ok.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
