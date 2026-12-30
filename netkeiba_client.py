"""netkeiba から JRA 開催日・出馬表・結果・馬履歴を取得するクライアント。"""
from __future__ import annotations

import json
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://race.netkeiba.com"
NAR_BASE = "https://nar.netkeiba.com"
DB = "https://db.netkeiba.com"
CACHE = Path("data/cache/horse_results")
CACHE.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "ja,en;q=0.9",
}

JRA_VENUE_CODES = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉",
}
NAR_VENUE_CODES = {
    "30": "門別", "35": "盛岡", "36": "水沢", "42": "浦和", "43": "船橋",
    "44": "大井", "45": "川崎", "46": "金沢", "47": "笠松", "48": "名古屋",
    "50": "園田", "51": "姫路", "54": "高知", "55": "佐賀", "65": "帯広",
}
VENUE_CODES = {**JRA_VENUE_CODES, **NAR_VENUE_CODES}


def infer_source(race_id: str) -> str:
    rid = str(race_id or "")
    if len(rid) >= 6 and rid[4:6] in NAR_VENUE_CODES:
        return "nar"
    return "jra"


def base_url(source: str = "jra") -> str:
    return NAR_BASE if source == "nar" else BASE

# 戦績ページ見出し → 追加取得キー（無い列は取らない）
HISTORY_EXTRA_HEADERS: dict[str, tuple[str, ...]] = {
    "タイム": ("タイム",),
    "着差": ("着差",),
    "通過": ("通過",),
    "ペース": ("ペース",),
    "上り": ("上り", "上がり", "後3F"),
    "馬体重": ("馬体重",),
}

# past_five に残す詳細キー（着順/人気に加えて精度向上用）
PAST_FIVE_DETAIL_KEYS = (
    "場", "レース名", "距離", "タイム", "着差", "馬場", "上り", "通過", "ペース",
)


class NetkeibaClient:
    def __init__(self, sleep: float = 0.2, session: requests.Session | None = None):
        self.sleep = sleep
        self.session = session or requests.Session()
        self.session.headers.update(HEADERS)

    def _get(self, url: str, encoding: Optional[str] = None) -> requests.Response:
        time.sleep(self.sleep)
        resp = self.session.get(url, timeout=40)
        resp.raise_for_status()
        if encoding:
            resp.encoding = encoding
        elif "db.netkeiba.com" in url:
            resp.encoding = resp.apparent_encoding or "euc-jp"
        else:
            if not resp.encoding or resp.encoding.lower() in ("iso-8859-1", "ascii"):
                resp.encoding = resp.apparent_encoding or "utf-8"
        return resp

    def _soup(self, url: str, encoding: Optional[str] = None) -> BeautifulSoup:
        return BeautifulSoup(self._get(url, encoding=encoding).text, "lxml")

    def list_race_ids(self, yyyymmdd: str) -> list[str]:
        url = f"{BASE}/top/race_list_sub.html?kaisai_date={yyyymmdd}"
        html = self._get(url).text
        return sorted(set(re.findall(r"race_id=(\d{12})", html)))

    def discover_kaisai_dates(
        self,
        center: Optional[date] = None,
        lookback: int = 28,
        lookahead: int = 14,
    ) -> list[str]:
        """周辺カレンダーを走査し、レースがある開催日を新しい順で返す。"""
        center = center or date.today()
        found = []
        for offset in range(-lookback, lookahead + 1):
            d = center + timedelta(days=offset)
            key = d.strftime("%Y%m%d")
            try:
                ids = self.list_race_ids(key)
            except Exception:
                ids = []
            if ids:
                found.append(d.strftime("%Y-%m-%d"))
        return sorted(found, reverse=True)

    def latest_kaisai_date(self, center: Optional[date] = None) -> Optional[str]:
        dates = self.discover_kaisai_dates(center=center)
        return dates[0] if dates else None

    def parse_race_id(self, race_id: str) -> dict[str, Any]:
        rid = str(race_id)
        if len(rid) != 12 or not rid.isdigit():
            return {"race_id": rid, "venue": "開催地不明", "race_no": None}
        venue_code = rid[4:6]
        return {
            "race_id": rid,
            "year": int(rid[0:4]),
            "venue_code": venue_code,
            "venue": VENUE_CODES.get(venue_code, "開催地不明"),
            "kai": int(rid[6:8]),
            "day": int(rid[8:10]),
            "race_no": int(rid[10:12]),
            "race_number": int(rid[10:12]),
        }

    def fetch_entries(self, race_id: str) -> list[dict]:
        """出馬表から出走馬一覧を返す（score用）。当日条件も残す。"""
        shutuba = self.fetch_shutuba(race_id)
        rows = []
        for h in shutuba.get("horses", []):
            rows.append({
                "race_id": race_id,
                "日付": shutuba.get("日付"),
                "レース": shutuba.get("race_no") or shutuba.get("race_number"),
                "馬名": h["馬名"],
                "horse_id": h.get("horse_id", ""),
                "馬番": h.get("馬番", ""),
                "枠": h.get("枠") or h.get("枠番", ""),
                "騎手": h.get("騎手", ""),
                "斤量": h.get("斤量", ""),
                "単勝オッズ": h.get("単勝オッズ", ""),
                "人気": h.get("人気", ""),
                "開催地": shutuba.get("venue", "開催地不明"),
                "距離": shutuba.get("距離", ""),
                "馬場": shutuba.get("馬場", ""),
                "レース名": shutuba.get("レース名", ""),
            })
        return rows

    def fetch_shutuba(self, race_id: str) -> dict[str, Any]:
        url = f"{BASE}/race/shutuba.html?race_id={race_id}"
        html = self._get(url).text
        soup = BeautifulSoup(html, "lxml")
        meta = self.parse_race_id(race_id)
        title = soup.title.get_text(strip=True) if soup.title else ""
        date_m = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", title) or re.search(
            r"(\d{4})年(\d{1,2})月(\d{1,2})日", html
        )
        race_date = None
        if date_m:
            race_date = (
                f"{int(date_m.group(1)):04d}-"
                f"{int(date_m.group(2)):02d}-"
                f"{int(date_m.group(3)):02d}"
            )

        race_name = ""
        h1 = soup.select_one("div.RaceName, h1")
        if h1:
            race_name = h1.get_text(" ", strip=True)

        # 本日の距離・馬場（RaceData01 など）
        race_dist = ""
        race_going = ""
        data01 = soup.select_one("div.RaceData01, div.RaceData02, span.RaceData01")
        data_txt = data01.get_text(" ", strip=True) if data01 else ""
        if not data_txt:
            # タイトル周辺のフォールバック
            data_txt = title
        dm = re.search(r"(芝|ダ|障)\s*(\d{3,4})", data_txt)
        if dm:
            race_dist = f"{dm.group(1)}{dm.group(2)}"
        gm = re.search(r"(良|稍重|稍|重|不良)", data_txt)
        if gm:
            race_going = gm.group(1).replace("稍", "稍重") if gm.group(1) == "稍" else gm.group(1)

        horses = []
        for tr in soup.select("table.Shutuba_Table tr.HorseList"):
            a = tr.select_one("span.HorseName a") or tr.select_one("a[href*='/horse/']")
            if not a:
                continue
            name = a.get_text(strip=True)
            href = a.get("href") or ""
            hid_m = re.search(r"/horse/(\w+)", href)
            horse_id = hid_m.group(1) if hid_m else ""
            umaban = ""
            waku = ""
            umaban_td = tr.select_one("td.Umaban, td[class*=Umaban]")
            if umaban_td:
                utxt = umaban_td.get_text(strip=True)
                if utxt.isdigit():
                    umaban = utxt
            waku_td = tr.select_one("td.Waku, td[class*=Waku]")
            if waku_td:
                wtxt = re.sub(r"\D", "", waku_td.get_text())
                if wtxt:
                    waku = wtxt
            # 枠順未定でも tr_N / select name=N に馬番が入る
            if not umaban:
                tr_id = tr.get("id") or ""
                m = re.search(r"tr_(\d+)", tr_id)
                if m:
                    umaban = m.group(1)
            if not umaban:
                sel = tr.select_one("select[name]")
                if sel and str(sel.get("name", "")).isdigit():
                    umaban = str(sel.get("name"))

            kinryo = ""
            for td in tr.find_all("td"):
                cls = " ".join(td.get("class") or [])
                txt = td.get_text(strip=True)
                if re.fullmatch(r"\d+(?:\.\d+)?", txt) and ("Txt_C" in cls or "Jockey" not in cls):
                    # 性齢と区別するため 40〜63 程度を斤量候補に
                    try:
                        v = float(txt)
                    except ValueError:
                        continue
                    if 40.0 <= v <= 63.0:
                        kinryo = txt
                        break
            jockey = ""
            jockey_td = tr.select_one("td.Jockey")
            if jockey_td:
                ja = jockey_td.select_one("a")
                jockey = (ja.get_text(strip=True) if ja else jockey_td.get_text(strip=True))

            shutuba_odds = ""
            shutuba_ninki = ""
            pop_cells = tr.select("td.Popular")
            if len(pop_cells) >= 2:
                shutuba_odds = _parse_odds_text(pop_cells[0].get_text(strip=True))
                shutuba_ninki = _num_or_blank(pop_cells[1].get_text(strip=True))
            else:
                odds_td = tr.select_one("td.Txt_R.Popular, td.Popular.Txt_R")
                ninki_td = tr.select_one("td.Popular_Ninki, td.Popular.Txt_C")
                shutuba_odds = _parse_odds_text(odds_td.get_text(strip=True) if odds_td else "")
                shutuba_ninki = _num_or_blank(ninki_td.get_text(strip=True) if ninki_td else "")

            horses.append({
                "race_id": race_id,
                "馬名": name,
                "horse_id": horse_id,
                "馬番": umaban,
                "枠": waku,
                "枠番": waku,
                "騎手": jockey,
                "斤量": kinryo,
                "単勝オッズ": shutuba_odds,
                "人気": shutuba_ninki,
                "horse_url": urljoin(f"{DB}/", href),
            })
        return {
            **meta,
            "日付": race_date,
            "レース名": race_name,
            "距離": race_dist,
            "馬場": race_going,
            "horses": horses,
            "url": url,
        }

    def fetch_results(self, race_id: str) -> dict[str, str]:
        """馬名 -> 着順（未確定なら空辞書）。"""
        result = self.fetch_result(race_id)
        out: dict[str, str] = {}
        for r in result.get("runners", []):
            finish = str(r.get("着順", "")).strip()
            name = r.get("馬名", "")
            if name and finish.isdigit():
                out[name] = finish
        return out

    def fetch_payouts(self, race_id: str, source: str | None = None) -> list[dict[str, Any]]:
        """結果ページから券種別払戻を取得（JRA/NAR自動切替）。"""
        detail = self.fetch_result_detail(race_id, source=source)
        return detail.get("payouts") or []

    def fetch_result_detail(self, race_id: str, source: str | None = None) -> dict[str, Any]:
        """着順・人気・払戻を結果ページから一括取得（JRA/NAR）。"""
        src = source or infer_source(race_id)
        url = f"{base_url(src)}/race/result.html?race_id={race_id}"
        soup = self._soup(url)
        horses: list[dict[str, str]] = []
        rows = [
            tr for tr in soup.select("table.RaceTable01 tr")
            if tr.select_one("td.Result_Num")
        ]
        if not rows:
            rows = soup.select("table.RaceTable01 tr.HorseList") or soup.select("tr.HorseList")
        for tr in rows:
            tds = tr.find_all("td")
            if len(tds) < 4:
                continue
            finish_td = tr.select_one("td.Result_Num")
            finish = finish_td.get_text(strip=True) if finish_td else tds[0].get_text(strip=True)
            a = tr.select_one("a[href*='/horse/']")
            name = a.get_text(strip=True) if a else ""
            if not name:
                hi = tr.select_one("td.Horse_Info")
                name = hi.get_text(strip=True) if hi else ""
            if not name:
                continue
            ban = ""
            for td in tr.select("td.Num"):
                cls = " ".join(td.get("class") or [])
                if re.search(r"Waku\d", cls):
                    continue
                ban = td.get_text(strip=True)
                break
            if not str(ban).isdigit() and len(tds) > 2:
                ban = tds[2].get_text(strip=True)
            odds_cells = [
                td.get_text(strip=True)
                for td in tds
                if "Odds" in " ".join(td.get("class") or [])
            ]
            ninki = odds_cells[0] if odds_cells else ""
            if not str(finish).isdigit() or not str(ban).isdigit():
                continue
            horses.append({
                "馬名": name,
                "馬番": str(int(ban)),
                "着順": str(int(finish)),
                "人気": ninki,
            })
        return {
            "race_id": str(race_id),
            "source": src,
            "horses": horses,
            "payouts": _parse_payout_tables(soup),
        }

    def fetch_result(self, race_id: str) -> dict[str, Any]:
        url = f"{BASE}/race/result.html?race_id={race_id}"
        html = self._get(url).text
        soup = BeautifulSoup(html, "lxml")
        meta = self.parse_race_id(race_id)
        title = soup.title.get_text(strip=True) if soup.title else ""
        date_m = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", title) or re.search(
            r"(\d{4})年(\d{1,2})月(\d{1,2})日", html
        )
        race_date = None
        if date_m:
            race_date = (
                f"{int(date_m.group(1)):04d}-"
                f"{int(date_m.group(2)):02d}-"
                f"{int(date_m.group(3)):02d}"
            )

        table = soup.select_one("table.RaceTable01")
        runners = []
        if table:
            for tr in table.find_all("tr"):
                a = tr.select_one("a[href*='/horse/']")
                if not a:
                    continue
                tds = [td.get_text(" ", strip=True) for td in tr.find_all("td")]
                if len(tds) < 5:
                    continue
                finish = tds[0]
                waku = tds[1] if len(tds) > 1 else ""
                umaban = tds[2] if len(tds) > 2 else ""
                pop = ""
                odds = ""
                for td in tr.find_all("td"):
                    cls = " ".join(td.get("class") or [])
                    txt = td.get_text(strip=True)
                    if "Popular" in cls or "Ninki" in cls:
                        pop = txt
                    if "Odds" in cls:
                        odds = txt
                if not pop:
                    for x in reversed(tds):
                        if re.fullmatch(r"\d{1,2}", x):
                            pop = x
                            break
                hid_m = re.search(r"/horse/(\w+)", a.get("href") or "")
                runners.append({
                    "race_id": race_id,
                    "馬名": a.get_text(strip=True),
                    "horse_id": hid_m.group(1) if hid_m else "",
                    "着順": finish,
                    "枠番": waku,
                    "馬番": umaban,
                    "人気": pop,
                    "単勝オッズ": odds,
                })
        return {
            **meta,
            "日付": race_date,
            "runners": runners,
            "url": url,
            "has_result": bool(runners),
        }

    def fetch_horse_history(
        self,
        horse_id: str,
        limit: int = 20,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        if not horse_id:
            return []
        cache_path = CACHE / f"{horse_id}.json"
        if use_cache and cache_path.exists():
            try:
                data = json.loads(cache_path.read_text(encoding="utf-8"))
                # 空配列キャッシュは毒（一度失敗すると永久に空履歴→指数~36）
                if data:
                    # 上がり/通過が一切無い古いキャッシュは再取得（精度向上用）
                    has_extra = any(
                        str(row.get("上り") or row.get("通過") or "").strip()
                        for row in data[:8]
                    )
                    garbled = any(
                        ("\ufffd" in str(row.get("場") or "")) or ("�" in str(row.get("場") or ""))
                        for row in data[:5]
                    )
                    if has_extra and not garbled:
                        return data[:limit] if limit else data
            except Exception:
                pass

        url = f"{DB}/horse/result/{horse_id}/"
        # UTF-8（meta charset）。euc-jp 強制は場名などが化ける
        soup = self._soup(url, encoding=None)
        table = soup.select_one("table.db_h_race_results")
        if not table:
            # 空結果はキャッシュしない
            try:
                if cache_path.exists():
                    cache_path.unlink()
            except Exception:
                pass
            return []

        header_cells = []
        header_tr = table.find("tr")
        if header_tr:
            header_cells = [th.get_text(strip=True) for th in header_tr.find_all(["th", "td"])]
        extra_idx = _history_extra_indexes(header_cells)

        rows = []
        for tr in table.find_all("tr")[1:]:
            tds = tr.find_all("td")
            if len(tds) < 12:
                continue
            cells = [td.get_text(strip=True) for td in tds]
            date_raw = cells[0]
            date_m = re.match(r"(\d{4})/(\d{1,2})/(\d{1,2})", date_raw)
            if not date_m:
                continue
            y, mo, d = map(int, date_m.groups())
            iso = f"{y:04d}-{mo:02d}-{d:02d}"
            jp = f"{y}年{mo}月{d}日"
            race_a = tr.select_one("a[href*='/race/']")
            race_id = ""
            if race_a:
                rm = re.search(r"/race/(\d{12})", race_a.get("href") or "")
                if rm:
                    race_id = rm.group(1)
            place_raw = cells[1]
            venue = re.sub(r"^\d+", "", place_raw)
            venue = re.sub(r"\d+$", "", venue)
            dist = cells[14] if len(cells) > 14 else ""
            if not re.search(r"(芝|ダ|障)", str(dist)):
                for c in cells:
                    if re.match(r"^(芝|ダ|障)\d+", c):
                        dist = c
                        break
            row = {
                "horse_id": horse_id,
                "年月日": jp,
                "日付": iso,
                "場": venue,
                "レース": cells[3],
                "レース名": cells[4],
                "頭数": cells[6],
                "枠番": cells[7],
                "馬番": cells[8],
                "単勝オッズ": cells[9],
                "人気": cells[10],
                "着順": cells[11],
                "騎手": cells[12] if len(cells) > 12 else "",
                "斤量": cells[13] if len(cells) > 13 else "",
                "距離": dist,
                "馬場": cells[16] if len(cells) > 16 else "",
                "タイム": cells[18] if len(cells) > 18 else "",
                "着差": cells[19] if len(cells) > 19 else "",
                "馬体重": cells[28] if len(cells) > 28 else "",
                "history_race_id": race_id,
            }
            for key, idx in extra_idx.items():
                if 0 <= idx < len(cells):
                    row[key] = cells[idx]
            rows.append(row)
            if limit and len(rows) >= limit:
                break

        if rows:
            cache_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
        return rows

    def past_five_for_score(self, history: list[dict], before_date: str) -> dict:
        """対象日より前の直近5走を score 用列に変換（時計/馬場/上がり含む）。"""
        target = _history_date_iso(before_date)
        past = []
        for h in history:
            d = _history_date_iso(h.get("日付") or h.get("年月日") or "")
            if not d or not target or d >= target:
                continue
            past.append(h)
            if len(past) >= 5:
                break
        out = {"実着順": ""}
        for i in range(1, 6):
            if i <= len(past):
                row = past[i - 1]
                out[f"着順{i}"] = _num_or_blank(row.get("着順"))
                out[f"人気{i}"] = _num_or_blank(row.get("人気"))
                for key in PAST_FIVE_DETAIL_KEYS:
                    out[f"{key}{i}"] = _safe_text(row.get(key))
            else:
                out[f"着順{i}"] = ""
                out[f"人気{i}"] = ""
                for key in PAST_FIVE_DETAIL_KEYS:
                    out[f"{key}{i}"] = ""
        return out


def _history_extra_indexes(headers: list[str]) -> dict[str, int]:
    if not headers:
        return {}
    pos: dict[str, int] = {}
    normalized = [str(h or "").strip() for h in headers]
    for key, names in HISTORY_EXTRA_HEADERS.items():
        for name in names:
            if name in normalized:
                pos[key] = normalized.index(name)
                break
    return pos


def _history_date_iso(value) -> str:
    s = str(value or "").strip().replace("/", "-")
    if not s:
        return ""
    m = re.search(r"(\d{4})[年\-/](\d{1,2})[月\-/](\d{1,2})", s)
    if not m:
        m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if not m:
        return ""
    try:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    except Exception:
        return ""


def _safe_text(v) -> str:
    s = str(v or "").strip()
    if not s or "\ufffd" in s or "�" in s:
        return ""
    return s


def _num_or_blank(v) -> str:
    s = str(v).strip()
    if not s or s in {"--", "**", "除外", "中止", "取消", "失格"}:
        return ""
    m = re.search(r"\d+", s)
    return m.group(0) if m else ""


def _parse_odds_text(v) -> str:
    s = str(v).strip().replace(",", "")
    if not s or s in {"---.-", "****", "**", "-", "--", "---"}:
        return ""
    m = re.search(r"\d+(?:\.\d+)?", s)
    return m.group(0) if m else ""


def venue_from_netkeiba_id(race_id: str) -> str:
    m = re.fullmatch(r"(\d{4})(\d{2})\d{6}", str(race_id))
    if m:
        return VENUE_CODES.get(m.group(2), "開催地不明")
    return "開催地不明"


def yyyymmdd(date_str: str) -> str:
    return date_str.replace("-", "")


def iso_from_yyyymmdd(value: str) -> str:
    v = re.sub(r"\D", "", value)
    return f"{v[0:4]}-{v[4:6]}-{v[6:8]}"


def _parse_yen(text: str) -> Optional[int]:
    m = re.search(r"([\d,]+)", str(text or ""))
    if not m:
        return None
    try:
        return int(m.group(1).replace(",", ""))
    except ValueError:
        return None


def _normalize_bet_type(label: str) -> str:
    t = str(label).strip().replace("３", "3").replace("　", "")
    mapping = {
        "単勝": "単勝",
        "複勝": "複勝",
        "枠連": "枠連",
        "馬連": "馬連",
        "ワイド": "ワイド",
        "馬単": "馬単",
        "3連複": "三連複",
        "三連複": "三連複",
        "3連単": "三連単",
        "三連単": "三連単",
    }
    return mapping.get(t, t)


def _parse_payout_tables(soup: BeautifulSoup) -> list[dict]:
    """Payout_Detail_Table から券種別払戻を抽出。"""
    out: list[dict] = []
    for table in soup.select("table.Payout_Detail_Table"):
        for tr in table.select("tr"):
            th = tr.select_one("th")
            if not th:
                continue
            bet_type = _normalize_bet_type(th.get_text(strip=True))
            result_td = tr.select_one("td.Result")
            payout_td = tr.select_one("td.Payout")
            ninki_td = tr.select_one("td.Ninki")
            if result_td is None or payout_td is None:
                continue

            combos: list[str] = []
            for ul in result_td.select("ul"):
                nums = re.findall(r"\d+", ul.get_text(" ", strip=True))
                if nums:
                    combos.append("-".join(nums))
            if not combos:
                nums = [
                    d.get_text(strip=True)
                    for d in result_td.select("div")
                    if d.get_text(strip=True).isdigit()
                ]
                if bet_type == "複勝":
                    combos = nums[:]
                elif nums:
                    combos = ["-".join(nums)]

            pays = [_parse_yen(x) for x in re.findall(r"[\d,]+円", payout_td.get_text(" ", strip=True))]
            pays = [p for p in pays if p is not None]
            ninkis = re.findall(r"\d+", ninki_td.get_text(" ", strip=True) if ninki_td else "")

            if bet_type == "複勝":
                for i, combo in enumerate(combos):
                    out.append({
                        "bet_type": bet_type,
                        "combination": str(combo),
                        "payout": pays[i] if i < len(pays) else (pays[0] if pays else None),
                        "ninki": ninkis[i] if i < len(ninkis) else "",
                    })
                continue

            if bet_type == "ワイド" and len(combos) == len(pays) and combos:
                for i, combo in enumerate(combos):
                    out.append({
                        "bet_type": bet_type,
                        "combination": combo,
                        "payout": pays[i],
                        "ninki": ninkis[i] if i < len(ninkis) else "",
                    })
                continue

            if combos:
                out.append({
                    "bet_type": bet_type,
                    "combination": combos[0],
                    "payout": pays[0] if pays else None,
                    "ninki": ninkis[0] if ninkis else "",
                })
    return out
