#!/usr/bin/env python3
"""予想品質 A/B バックテスト（本線コード非改修）。

既存 scores_*.csv の因子列を再合成し、指数バリエーションと本命選定ルールを
人気ベースラインと比較して評価する。areru_engine のウェイトは変更しない。

Usage:
  python3 scripts/quality_ab_backtest.py
  python3 scripts/quality_ab_backtest.py --dates 2026-07-12,2026-11-22
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRED_DIR = ROOT / "data" / "predictions_by_date"
DATA = ROOT / "data"
RESULTS_CSV = DATA / "results.csv"
OUT_JSON = DATA / "quality_ab_report.json"
OUT_CSV = DATA / "quality_ab_variants.csv"

DEFAULT_WEIGHTS = {
    "performance": 0.28,
    "upset": 0.24,
    "consistency": 0.12,
    "trend": 0.12,
    "value": 0.14,
    "context": 0.10,
}

FAC = {
    "performance": "因子_performance",
    "upset": "因子_upset",
    "consistency": "因子_consistency",
    "trend": "因子_trend",
    "value": "因子_value",
    "context": "因子_context",
}


def _clean(s) -> str:
    t = str(s or "").strip()
    t = t.replace("\u3000", "").replace(" ", "")
    t = re.sub(r"[［\[] captive[］\]]", "", t)
    return t


def _norm_race_id(x) -> str:
    if pd.isna(x):
        return ""
    s = str(x).strip()
    if re.fullmatch(r"\d+\.0", s):
        s = s[:-2]
    return s


def _spearman(a, b) -> float:
    a = pd.Series(np.asarray(a, dtype=float))
    b = pd.Series(np.asarray(b, dtype=float))
    mask = a.notna() & b.notna()
    a, b = a[mask], b[mask]
    if len(a) < 5:
        return float("nan")
    ra, rb = a.rank(), b.rank()
    if float(ra.std()) == 0 or float(rb.std()) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _hist_n(row) -> int:
    n = 0
    for i in range(1, 6):
        v = row.get(f"着順{i}")
        if pd.isna(v) or str(v).strip() in ("", "nan", "None"):
            continue
        try:
            int(float(v))
            n += 1
        except (TypeError, ValueError):
            pass
    return n


def _weighted(df: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    total = sum(weights.values())
    w = {k: v / total for k, v in weights.items()}
    out = pd.Series(0.0, index=df.index)
    for k, col in FAC.items():
        if k not in w:
            continue
        out = out + pd.to_numeric(df[col], errors="coerce").fillna(35.0) * w[k]
    return out


def _variants(df: pd.DataFrame) -> dict[str, pd.Series]:
    w = DEFAULT_WEIGHTS
    no_uv = {k: v for k, v in w.items() if k not in ("upset", "value")}
    no_u = {k: v for k, v in w.items() if k != "upset"}
    no_v = {k: v for k, v in w.items() if k != "value"}
    ability = {k: w[k] for k in ("performance", "consistency", "trend", "context")}
    pc = {"performance": 0.70, "consistency": 0.30}
    rebalanced = {
        "performance": 0.42,
        "consistency": 0.28,
        "trend": 0.12,
        "context": 0.08,
        "upset": 0.05,
        "value": 0.05,
    }
    return {
        "現行指数": pd.to_numeric(df["AREru指数"], errors="coerce"),
        "wsum再現": _weighted(df, w),
        "upset除外": _weighted(df, no_u),
        "value除外": _weighted(df, no_v),
        "upset+value除外": _weighted(df, no_uv),
        "能力寄り": _weighted(df, ability),
        "perf+cons": _weighted(df, pc),
        "再配分A": _weighted(df, rebalanced),
        "perf単独": pd.to_numeric(df["因子_performance"], errors="coerce"),
    }


def _eval_score_variant(df: pd.DataFrame, col: str, ascending: bool = False) -> dict:
    wins = rens = fukus = 0
    n = 0
    c4 = c5 = n4 = n5 = 0
    spears: list[float] = []
    for _, g in df.groupby(["date", "race_id"]):
        g = g.dropna(subset=[col, "着順"])
        if len(g) < 5 or g[col].nunique() < 2:
            continue
        g = g.copy()
        g["_r"] = g[col].rank(ascending=ascending, method="min")
        top = g[g["_r"] == 1]
        if top.empty:
            continue
        fin = float(top.iloc[0]["着順"])
        n += 1
        wins += int(fin == 1)
        rens += int(fin <= 2)
        fukus += int(fin <= 3)
        fin12 = set(g[g["着順"].between(1, 2)]["馬名_c"])
        fin123 = set(g[g["着順"].between(1, 3)]["馬名_c"])
        if len(fin12) == 2:
            pick4 = set(g.nsmallest(4, "_r")["馬名_c"])
            c4 += int(fin12.issubset(pick4))
            n4 += 1
        if len(fin123) == 3:
            pick5 = set(g.nsmallest(5, "_r")["馬名_c"])
            c5 += int(fin123.issubset(pick5))
            n5 += 1
        s = _spearman(g["_r"], g["着順"])
        if pd.notna(s):
            spears.append(s)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "win_pct": round(100 * wins / n, 1),
        "ren_pct": round(100 * rens / n, 1),
        "fuku_pct": round(100 * fukus / n, 1),
        "box4_umaren_cover_pct": round(100 * c4 / max(n4, 1), 1),
        "box5_sanren_cover_pct": round(100 * c5 / max(n5, 1), 1),
        "spearman": round(float(np.mean(spears)), 3) if spears else None,
    }


def _load_frame(dates: list[str]) -> pd.DataFrame:
    parts = []
    for d in dates:
        path = PRED_DIR / f"scores_{d}.csv"
        if not path.exists():
            continue
        s = pd.read_csv(path, encoding="utf-8-sig")
        s["race_id"] = s["race_id"].map(_norm_race_id).astype(str)
        s["date"] = d
        s["馬名_c"] = s["馬名"].map(_clean)
        keep = [
            "date",
            "race_id",
            "馬名_c",
            "AREru指数",
            "着順1",
            "着順2",
            "着順3",
            "着順4",
            "着順5",
            *FAC.values(),
        ]
        parts.append(s[[c for c in keep if c in s.columns]])
    if not parts:
        raise SystemExit("no scores found under data/predictions_by_date/")
    sc = pd.concat(parts, ignore_index=True)
    for c in ["AREru指数", *FAC.values()]:
        if c in sc.columns:
            sc[c] = pd.to_numeric(sc[c], errors="coerce")

    res = pd.read_csv(RESULTS_CSV, encoding="utf-8-sig")
    res["race_id"] = res["race_id"].map(_norm_race_id).astype(str)
    res["date"] = res["date"].astype(str)
    res["馬名_c"] = res["馬名"].map(_clean)
    res["着順"] = pd.to_numeric(res["着順"], errors="coerce")
    res["人気"] = pd.to_numeric(res["人気"], errors="coerce")
    res["確定オッズ"] = pd.to_numeric(res["確定オッズ"], errors="coerce")
    res = res[res["date"].isin(dates)][
        ["date", "race_id", "馬名_c", "着順", "人気", "確定オッズ", "source"]
    ]
    m = sc.merge(res, on=["date", "race_id", "馬名_c"], how="inner")
    m["hist_n"] = m.apply(_hist_n, axis=1)
    return m


def _honmei_ab(dates: list[str], m: pd.DataFrame) -> dict:
    preds = []
    for d in dates:
        path = PRED_DIR / f"predictions_{d}.csv"
        if not path.exists():
            continue
        pr = pd.read_csv(path, encoding="utf-8-sig")
        pr["race_id"] = pr["race_id"].map(_norm_race_id).astype(str)
        pr["date"] = d
        pr["本命_c"] = pr["本命"].map(_clean)
        cols = ["date", "race_id", "本命_c"]
        for c in ("本命人気", "シミュレーション3着内率", "相対ランク"):
            if c in pr.columns:
                cols.append(c)
        preds.append(pr[cols])
    if not preds:
        return {}
    pred = pd.concat(preds, ignore_index=True)

    variants = _variants(m)
    m2 = m.copy()
    for name, series in variants.items():
        m2[name] = series

    win = m[m["着順"] == 1][["date", "race_id", "馬名_c"]].rename(columns={"馬名_c": "winner"})
    top3 = m[m["着順"] <= 3].groupby(["date", "race_id"])["馬名_c"].apply(set).rename("top3")
    src = m.groupby(["date", "race_id"])["source"].first().reset_index()

    def top_name(col: str, ascending: bool = False) -> pd.DataFrame:
        g = (
            m2.sort_values(col, ascending=ascending)
            .groupby(["date", "race_id"], as_index=False)
            .first()
        )
        return g[["date", "race_id", "馬名_c"]].rename(columns={"馬名_c": col})

    idx = top_name("現行指数")
    ability = top_name("能力寄り")
    pc = top_name("perf+cons")
    reb = top_name("再配分A")
    nov = top_name("upset+value除外")
    pop = top_name("人気", ascending=True)

    mp = (
        pred.merge(win, on=["date", "race_id"])
        .merge(top3, on=["date", "race_id"])
        .merge(src, on=["date", "race_id"])
        .merge(idx, on=["date", "race_id"])
        .merge(ability, on=["date", "race_id"])
        .merge(pc, on=["date", "race_id"])
        .merge(reb, on=["date", "race_id"])
        .merge(nov, on=["date", "race_id"])
        .merge(pop, on=["date", "race_id"])
    )

    rules = {
        "現行本命(CSV)": "本命_c",
        "指数1位": "現行指数",
        "upset+value除外1位": "upset+value除外",
        "能力寄り1位": "能力寄り",
        "perf+cons1位": "perf+cons",
        "再配分A1位": "再配分A",
        "1番人気": "人気",
    }
    out = {}
    for label, col in rules.items():
        win_rate = float((mp[col] == mp["winner"]).mean())
        in3 = float(mp.apply(lambda r: r[col] in r["top3"], axis=1).mean())
        eq_pop = float((mp[col] == mp["人気"]).mean())
        out[label] = {
            "n": int(len(mp)),
            "win_pct": round(100 * win_rate, 1),
            "in3_pct": round(100 * in3, 1),
            "eq_pop1_pct": round(100 * eq_pop, 1),
        }
    disagree = mp[mp["本命_c"] != mp["人気"]]
    if len(disagree):
        out["現行本命_vs人気_不一致時"] = {
            "n": int(len(disagree)),
            "honmei_win_pct": round(100 * float((disagree["本命_c"] == disagree["winner"]).mean()), 1),
            "pop1_win_pct": round(100 * float((disagree["人気"] == disagree["winner"]).mean()), 1),
            "ability_win_pct": round(
                100 * float((disagree["能力寄り"] == disagree["winner"]).mean()), 1
            ),
            "rebalance_win_pct": round(
                100 * float((disagree["再配分A"] == disagree["winner"]).mean()), 1
            ),
        }
    return out


def _split_metrics(df: pd.DataFrame, variants: dict[str, pd.Series]) -> list[dict]:
    df = df.copy()
    for k, v in variants.items():
        df[k] = v
    good_share = df.groupby(["date", "race_id"])["hist_n"].transform(lambda s: (s >= 4).mean())
    slices = [
        ("all", df),
        ("early", df[df["date"] < "2026-11-01"]),
        ("late", df[df["date"] >= "2026-11-01"]),
        ("jra", df[df["source"] == "jra"]),
        ("nar", df[df["source"] == "nar"]),
        ("hist_good", df[good_share >= 0.8]),
    ]
    rows: list[dict] = []
    for period, sub in slices:
        if sub.empty or sub.groupby(["date", "race_id"]).ngroups < 8:
            continue
        for name in list(variants.keys()) + ["人気", "確定オッズ"]:
            asc = name in ("人気", "確定オッズ")
            st = _eval_score_variant(sub, name, ascending=asc)
            if st.get("n", 0) < 8:
                continue
            rows.append({"period": period, "variant": name, **st})
    return rows


def _discover_dates(explicit: list[str] | None) -> list[str]:
    if explicit:
        return explicit
    if not RESULTS_CSV.exists():
        raise SystemExit(f"missing {RESULTS_CSV}")
    res_dates = set(pd.read_csv(RESULTS_CSV, encoding="utf-8-sig", usecols=["date"])["date"].astype(str))
    score_dates = sorted(
        p.stem.replace("scores_", "")
        for p in PRED_DIR.glob("scores_*.csv")
        if p.stem.replace("scores_", "") in res_dates
    )
    return score_dates


def run(dates: list[str] | None = None) -> dict:
    dates = _discover_dates(dates)
    # Prefer the denser band used in prior BOX study; fall back to all overlap.
    boxish = [d for d in dates if "2026-06-25" <= d <= "2026-11-23"]
    use = boxish if len(boxish) >= 5 else dates
    print(f"dates={len(use)} ({use[0]} .. {use[-1]})")
    m = _load_frame(use)
    print(f"rows={len(m)} races={m.groupby(['date', 'race_id']).ngroups}")

    variants = _variants(m)
    rows = _split_metrics(m, variants)
    pdf = pd.DataFrame(rows)
    pdf.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    all_rows = pdf[pdf["period"] == "all"].sort_values("win_pct", ascending=False)
    honmei = _honmei_ab(use, m)

    base_early = pdf[(pdf.period == "early") & (pdf.variant == "現行指数")]
    base_late = pdf[(pdf.period == "late") & (pdf.variant == "現行指数")]
    stable = []
    if len(base_early) and len(base_late):
        be, bl = float(base_early.iloc[0]["win_pct"]), float(base_late.iloc[0]["win_pct"])
        for v in variants:
            e = pdf[(pdf.period == "early") & (pdf.variant == v)]
            l = pdf[(pdf.period == "late") & (pdf.variant == v)]
            a = pdf[(pdf.period == "all") & (pdf.variant == v)]
            if e.empty or l.empty or a.empty:
                continue
            if float(e.iloc[0]["win_pct"]) > be and float(l.iloc[0]["win_pct"]) > bl:
                stable.append(
                    {
                        "variant": v,
                        "all_win": float(a.iloc[0]["win_pct"]),
                        "early_win": float(e.iloc[0]["win_pct"]),
                        "late_win": float(l.iloc[0]["win_pct"]),
                        "all_box4": float(a.iloc[0]["box4_umaren_cover_pct"]),
                        "all_box5": float(a.iloc[0]["box5_sanren_cover_pct"]),
                    }
                )
    stable = sorted(stable, key=lambda x: -x["all_win"])

    # period detail for top candidates
    focus = ["現行指数", "upset+value除外", "能力寄り", "perf+cons", "再配分A", "人気"]
    period_focus = pdf[pdf["variant"].isin(focus)].sort_values(["variant", "period"])

    report = {
        "scope": {
            "dates_from": use[0],
            "dates_to": use[-1],
            "n_dates": len(use),
            "n_rows": int(len(m)),
            "n_races": int(m.groupby(["date", "race_id"]).ngroups),
            "note": "Offline reweight of existing factor columns; engine code unchanged.",
        },
        "baseline_weights": DEFAULT_WEIGHTS,
        "score_variants_all": all_rows.to_dict(orient="records"),
        "period_focus": period_focus.to_dict(orient="records"),
        "stable_vs_current_both_periods": stable,
        "honmei_selection": honmei,
        "recommendation": [],
    }

    if stable:
        best = stable[0]
        report["recommendation"].append(
            f"スコア: '{best['variant']}' が前半/後半とも現行超え（勝率 {best['all_win']}% / "
            f"馬連BOX4カバー {best['all_box4']}% / 三連複BOX5カバー {best['all_box5']}%）。"
        )
    pop = all_rows[all_rows.variant == "人気"]
    cur = all_rows[all_rows.variant == "現行指数"]
    if len(pop) and len(cur):
        report["recommendation"].append(
            f"市場ギャップは残る（人気勝率 {pop.iloc[0]['win_pct']}% vs 現行 {cur.iloc[0]['win_pct']}%）。"
            "ウェイト改修は必要だが銀の弾丸ではない。"
        )
    if honmei:
        h = honmei.get("現行本命(CSV)", {})
        a = honmei.get("能力寄り1位", {})
        r = honmei.get("再配分A1位", {})
        p = honmei.get("1番人気", {})
        report["recommendation"].append(
            f"本命選定: 現行 {h.get('win_pct')}% / 能力寄り {a.get('win_pct')}% / "
            f"再配分A {r.get('win_pct')}% / 1番人気 {p.get('win_pct')}%。"
        )

    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUT_JSON}")
    print(f"wrote {OUT_CSV}")
    print("\n=== ALL variants by win% ===")
    cols = ["variant", "n", "win_pct", "fuku_pct", "box4_umaren_cover_pct", "box5_sanren_cover_pct", "spearman"]
    print(all_rows[cols].to_string(index=False))
    print("\n=== stable both periods ===")
    print(json.dumps(stable, ensure_ascii=False, indent=2))
    print("\n=== honmei ===")
    print(json.dumps(honmei, ensure_ascii=False, indent=2))
    print("\n=== recommendation ===")
    for line in report["recommendation"]:
        print("-", line)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dates", default="", help="comma-separated YYYY-MM-DD")
    args = ap.parse_args()
    dates = [x.strip() for x in args.dates.split(",") if x.strip()] or None
    run(dates)


if __name__ == "__main__":
    main()
