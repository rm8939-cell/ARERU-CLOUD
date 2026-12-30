"""Track B (NAR): 地方の馬連/ワイド BOX 回収をオフライン評価する。

入力: data/nar/predictions_by_date/{scores,predictions}_*.csv
払戻: data/nar/payouts.csv（不足分は nar.netkeiba.com から取得）

NAR の勝負ランクは A/B/C/D（JRA の S/A 相当は A、広めに A/B）。
AREru指数_raw が無い日が多いので raw 一致フィルタは任意。

暫定本線（ship）:
  ワイドBOX4 × A/B × GAP>=6 × 1人気オッズ>=2.8
    → 着順矯正後 n≈150 / 回収~120% / boot p05≈81（JRA本線の boot≥100 未達）
  apply_nar_track_b_box() / annotate_nar_box.py で predictions に書き込む。
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd

from areru_engine import clean_name
from box_roi_backtest import (
    UNIT,
    _fav_odds,
    _norm_combo,
    _result_row,
    _score_gap12,
    eval_box,
    eval_wide_box,
    eval_win_place,
    finish_umabans,
    payout_map,
    top_umabans,
)
from netkeiba_client import NetkeibaClient, infer_source

DATA = Path("data/nar")
PRED = DATA / "predictions_by_date"
PAYOUTS = DATA / "payouts.csv"


def load_scores() -> pd.DataFrame:
    parts = []
    for p in sorted(PRED.glob("scores_*.csv")):
        parts.append(pd.read_csv(p, encoding="utf-8-sig"))
    if not parts:
        return pd.DataFrame()
    m = pd.concat(parts, ignore_index=True)
    if "source" in m.columns:
        m = m[m["source"].astype(str) == "nar"]
    m["race_id"] = m["race_id"].astype(str)
    m["馬名_c"] = m["馬名"].map(clean_name)
    m["着順"] = pd.to_numeric(m["実着順"], errors="coerce")
    m["人気"] = pd.to_numeric(m["人気"], errors="coerce")
    m["AREru指数"] = pd.to_numeric(m["AREru指数"], errors="coerce")
    if "AREru指数_raw" in m.columns:
        m["AREru指数_raw"] = pd.to_numeric(m["AREru指数_raw"], errors="coerce")
    m["単勝オッズ"] = pd.to_numeric(m.get("単勝オッズ"), errors="coerce")
    m["馬番"] = pd.to_numeric(m["馬番"], errors="coerce")
    m["日付"] = m["日付"].astype(str)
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
    if "source" in pr.columns:
        pr = pr[pr["source"].astype(str) == "nar"]
    pr["race_id"] = pr["race_id"].astype(str)
    return pr


def ensure_payouts(race_ids: list[str], force: bool = False) -> pd.DataFrame:
    existing = pd.DataFrame()
    have: set[str] = set()
    if PAYOUTS.exists() and not force:
        existing = pd.read_csv(PAYOUTS, encoding="utf-8-sig")
        existing["race_id"] = existing["race_id"].astype(str)
        have = set(existing["race_id"].unique())

    missing = [r for r in race_ids if r not in have and infer_source(r) == "nar"]
    if not missing:
        return existing

    client = NetkeibaClient(sleep=0.18)
    rows = []
    for i, rid in enumerate(missing, 1):
        try:
            pays = client.fetch_payouts(rid, source="nar")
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
                "source": "nar",
            })
        if i % 20 == 0 or i == len(missing):
            print(f"  nar payouts {i}/{len(missing)}")

    fresh = pd.DataFrame(rows)
    if len(existing) and "source" not in existing.columns:
        existing["source"] = existing["race_id"].map(infer_source)
    out = pd.concat([existing, fresh], ignore_index=True) if len(existing) else fresh
    out.to_csv(PAYOUTS, index=False, encoding="utf-8-sig")
    print(f"✅ {PAYOUTS}: {out['race_id'].nunique()} races / {len(out)} rows")
    return out


def _print_row(label: str, r: dict) -> None:
    print(
        f"{label} {r['bet_type']}BOX{r['top_n']}: "
        f"n={r['races']} hit={r['hit_rate_pct']}% roi={r['roi_pct']}% "
        f"P={r['payout']} I={r['investment']}"
    )


def _parse_combo_umabans(combo: object) -> list[int]:
    parts = str(combo).replace("–", "-").replace("—", "-").split("-")
    out: list[int] = []
    for p in parts:
        p = p.strip()
        if p.isdigit():
            out.append(int(p))
    return out


def overlay_finishes_from_payouts(scores: pd.DataFrame, payouts: pd.DataFrame) -> pd.DataFrame:
    """偽の実着順を払戻から復元。馬連=1-2着、三連複の残り1頭=3着。"""
    umaren: dict[str, list[int]] = {}
    for _, row in payouts[payouts["bet_type"].astype(str) == "馬連"].iterrows():
        bans = _parse_combo_umabans(row.get("combination"))
        if len(bans) == 2:
            umaren[str(row["race_id"])] = bans

    san: dict[str, list[int]] = {}
    for _, row in payouts[payouts["bet_type"].astype(str) == "三連複"].iterrows():
        bans = _parse_combo_umabans(row.get("combination"))
        if len(bans) == 3:
            san[str(row["race_id"])] = bans

    rids = set(umaren) | set(san)
    if not rids:
        return scores

    out = scores.copy()
    out["着順"] = pd.to_numeric(out["着順"], errors="coerce")
    fixed = 0
    for rid in rids:
        mask = out["race_id"].astype(str) == rid
        if not mask.any():
            continue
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
        if not place:
            continue
        for i in out.index[mask]:
            ban = out.at[i, "馬番"]
            if pd.isna(ban):
                continue
            out.at[i, "着順"] = place.get(int(ban), 99)
        fixed += 1
    print(f"overlay finishes from payouts: {fixed} races")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch-payouts", action="store_true")
    ap.add_argument("--force-fetch", action="store_true")
    ap.add_argument("--out", default="data/nar/box_roi_report.csv")
    args = ap.parse_args()

    scores = load_scores()
    preds = load_predictions()
    if scores.empty:
        raise SystemExit("no NAR scores under data/nar/predictions_by_date/")

    # only races with finishes
    finished = scores.dropna(subset=["着順", "AREru指数", "馬番"])["race_id"].unique().tolist()
    print(f"NAR scores races={scores['race_id'].nunique()} finished={len(finished)}")

    if args.fetch_payouts or not PAYOUTS.exists():
        payouts = ensure_payouts(finished, force=args.force_fetch)
    else:
        payouts = pd.read_csv(PAYOUTS, encoding="utf-8-sig")
        payouts["race_id"] = payouts["race_id"].astype(str)
        print(f"payouts races={payouts['race_id'].nunique()} (no auto-fetch; pass --fetch-payouts)")

    # restrict scores to races that have payouts + 三連複で着順を矯正
    have = set(payouts["race_id"].unique())
    scores = scores[scores["race_id"].isin(have)].copy()
    scores = overlay_finishes_from_payouts(scores, payouts)
    # 評価は三連複があるレースに限定（着順の真値が取れる）
    have_san = set(payouts[payouts["bet_type"].astype(str) == "三連複"]["race_id"].astype(str))
    scores = scores[scores["race_id"].isin(have_san)].copy()
    print(f"eval races with 三連複 payouts={scores['race_id'].nunique()}")

    meta: dict[str, dict] = {}
    if not preds.empty:
        for _, row in preds.iterrows():
            meta[str(row["race_id"])] = row.to_dict()

    rows = []

    def add(r: dict, method: str) -> None:
        r = dict(r)
        r["method"] = method
        rows.append(r)
        _print_row(method, r)

    # baselines
    for bet, top_n, fin_n in [("馬連", 3, 2), ("馬連", 4, 2), ("三連複", 5, 3)]:
        for select, asc, label in [
            ("AREru指数", False, "指数上位"),
            ("人気", True, "人気上位"),
        ]:
            add(
                eval_box(
                    scores, payouts,
                    bet_type=bet, top_n=top_n, finish_n=fin_n,
                    select_col=select, ascending=asc,
                ),
                label,
            )

        filter_specs = []
        if meta:
            filter_specs.extend([
                ("Aのみ", lambda rid, g: str(meta.get(rid, {}).get("勝負ランク", "")) == "A"),
                ("A/B", lambda rid, g: str(meta.get(rid, {}).get("勝負ランク", "")) in {"A", "B"}),
                ("買い候補券種", lambda rid, g, _b=bet: str(meta.get(rid, {}).get(f"{_b}判定", "")) == "買い候補"),
            ])
        filter_specs.extend([
            ("1人気オッズ<2.5", lambda rid, g: _fav_odds(g) < 2.5),
            ("1人気オッズ<2.8", lambda rid, g: _fav_odds(g) < 2.8),
            ("1人気オッズ>=2.5", lambda rid, g: _fav_odds(g) >= 2.5),
            ("gap12>=6", lambda rid, g: _score_gap12(g) >= 6),
            ("gap12>=7", lambda rid, g: _score_gap12(g) >= 7),
            ("A×gap>=6", lambda rid, g: (
                str(meta.get(rid, {}).get("勝負ランク", "")) == "A" and _score_gap12(g) >= 6
            )),
            ("A/B×gap>=6", lambda rid, g: (
                str(meta.get(rid, {}).get("勝負ランク", "")) in {"A", "B"} and _score_gap12(g) >= 6
            )),
            ("A×gap>=6×fav<2.8", lambda rid, g: (
                str(meta.get(rid, {}).get("勝負ランク", "")) == "A"
                and _score_gap12(g) >= 6
                and _fav_odds(g) < 2.8
            )),
            ("A/B×gap>=6×fav<2.8", lambda rid, g: (
                str(meta.get(rid, {}).get("勝負ランク", "")) in {"A", "B"}
                and _score_gap12(g) >= 6
                and _fav_odds(g) < 2.8
            )),
            ("買い×gap>=6", lambda rid, g, _b=bet: (
                str(meta.get(rid, {}).get(f"{_b}判定", "")) == "買い候補" and _score_gap12(g) >= 6
            )),
        ])
        for name, fn in filter_specs:
            add(
                eval_box(
                    scores, payouts,
                    bet_type=bet, top_n=top_n, finish_n=fin_n,
                    select_col="AREru指数", ascending=False,
                    race_filter=fn,
                ),
                f"指数|{name}",
            )

    # ワイド
    for top_n in (3, 4):
        for select, asc, label in [
            ("AREru指数", False, "指数上位"),
            ("人気", True, "人気上位"),
        ]:
            add(eval_wide_box(scores, payouts, top_n=top_n, select_col=select, ascending=asc), label)

        wide_filters = [
            ("Aのみ", lambda rid, g: str(meta.get(rid, {}).get("勝負ランク", "")) == "A"),
            ("A/B", lambda rid, g: str(meta.get(rid, {}).get("勝負ランク", "")) in {"A", "B"}),
            ("ワイド買い候補", lambda rid, g: str(meta.get(rid, {}).get("ワイド判定", "")) == "買い候補"),
            ("gap12>=6", lambda rid, g: _score_gap12(g) >= 6),
            ("gap12>=7", lambda rid, g: _score_gap12(g) >= 7),
            ("1人気オッズ<2.8", lambda rid, g: _fav_odds(g) < 2.8),
            ("A×gap>=6", lambda rid, g: (
                str(meta.get(rid, {}).get("勝負ランク", "")) == "A" and _score_gap12(g) >= 6
            )),
            ("A/B×gap>=6", lambda rid, g: (
                str(meta.get(rid, {}).get("勝負ランク", "")) in {"A", "B"} and _score_gap12(g) >= 6
            )),
            ("A×gap>=6×fav<2.8", lambda rid, g: (
                str(meta.get(rid, {}).get("勝負ランク", "")) == "A"
                and _score_gap12(g) >= 6
                and _fav_odds(g) < 2.8
            )),
            ("A/B×gap>=6×fav<2.8", lambda rid, g: (
                str(meta.get(rid, {}).get("勝負ランク", "")) in {"A", "B"}
                and _score_gap12(g) >= 6
                and _fav_odds(g) < 2.8
            )),
            ("ワイド買い×gap>=6", lambda rid, g: (
                str(meta.get(rid, {}).get("ワイド判定", "")) == "買い候補" and _score_gap12(g) >= 6
            )),
        ]
        for name, fn in wide_filters:
            add(
                eval_wide_box(
                    scores, payouts, top_n=top_n, select_col="AREru指数",
                    race_filter=fn,
                ),
                f"指数|{name}",
            )

    # 単勝/複勝 sanity
    for bet, n in [("単勝", 1), ("複勝", 1)]:
        add(
            eval_win_place(scores, payouts, bet_type=bet, select_col="AREru指数", top_n=n),
            "指数上位",
        )
        add(
            eval_win_place(scores, payouts, bet_type=bet, select_col="人気", ascending=True, top_n=n),
            "人気上位",
        )
        if meta:
            add(
                eval_win_place(
                    scores, payouts, bet_type=bet, select_col="AREru指数", top_n=n,
                    race_filter=lambda rid, g: str(meta.get(rid, {}).get("勝負ランク", "")) in {"A", "B"},
                ),
                "指数|A/B",
            )

    summary = pd.DataFrame([{k: v for k, v in r.items() if k != "details"} for r in rows])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"\n✅ {args.out}")
    ok = summary[summary["races"] >= 20].sort_values("roi_pct", ascending=False)
    print("\nTOP ROI (n>=20):")
    print(ok.head(25).to_string(index=False))
    print("\nTOP ワイド (n>=20):")
    w = ok[ok["bet_type"] == "ワイド"].head(15)
    print(w.to_string(index=False) if len(w) else "(none)")


if __name__ == "__main__":
    main()
