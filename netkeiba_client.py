"""netkeiba から JRA/NAR 開催日・出馬表・結果・馬履歴を取得するクライアント。"""
from __future__ import annotations

import json
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://race.netkeiba.com"
NAR_BASE = "https://nar.netkeiba.com"
DB = "https://db.netkeiba.com"
CACHE = Path("data/cache/horse_results")
CACHE.mkdir(parents=True, exist_ok=True)
JST = timezone(timedelta(hours=9))

# JRA: 01-10 / NAR: 30台〜
JRA_VENUE_CODES = {
    "01": "札幌", "02": "函館", "03": "福島", "04": "新潟", "05": "東京",
    "06": "中山", "07": "中京", "08": "京都", "09": "阪神", "10": "小倉",
}
NAR_VENUE_CODES = {
    "30": "門別", "35": "盛岡", "36": "水沢",
    "42": "浦和", "43": "船橋", "44": "大井", "45": "川崎",
    "46": "金沢", "47": "笠松", "48": "名古屋",
    "50": "園田", "51": "姫路",
    "54": "高知", "55": "佐賀",
    "65": "帯広",
}
VENUE_CODES = {**JRA_VENUE_CODES, **NAR_VENUE_CODES}
_VENUE_NAME_SET = set(VENUE_CODES.values())

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0.0.0 Safari/537.36"
)

# 戦績1行の既存キー（旧キャッシュもこの並び）
HISTORY_BASE_KEYS = (
    "年月日", "場", "レース", "レース名", "頭数", "人気", "着順",
    "騎手", "斤量", "距離", "馬場",
)
# 追加取得する項目 → 戦績ページの見出し候補（見出しが無い場合は取得しない）
HISTORY_EXTRA_HEADERS: dict[str, tuple[str, ...]] = {
    "馬体重": ("馬体重",),
    "タイム": ("タイム",),
    "着差": ("着差",),
    "通過": ("通過",),
    "ペース": ("ペース",),
    "上り": ("上り", "上がり", "後3F"),
}
HISTORY_EXTRA_KEYS = tuple(HISTORY_EXTRA_HEADERS.keys())
HISTORY_ROW_KEYS = HISTORY_BASE_KEYS + HISTORY_EXTRA_KEYS


def _history_extra_indexes(headers: list[str]) -> dict[str, int]:
    """戦績テーブルの見出しから追加項目の列位置を引く。無い項目は返さない。"""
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


def normalize_history_row(row: dict) -> dict:
    """戦績1行を既定キーで補完（旧キャッシュ互換）。値は捏造しない。"""
    if not isinstance(row, dict):
        return {k: "" for k in HISTORY_ROW_KEYS}
    out = {k: "" for k in HISTORY_ROW_KEYS}
    out.update({k: ("" if v is None else v) for k, v in row.items()})
    return out


def normalize_history_rows(rows) -> list[dict]:
    """戦績リストを正規化。壊れたキャッシュは空リストとして扱う。"""
    if not isinstance(rows, list):
        return []
    return [normalize_history_row(r) for r in rows if isinstance(r, dict)]


def history_row_has_extras(row: dict) -> bool:
    """追加項目のいずれかに実データが入っているか（表示可否の判定用）。"""
    if not isinstance(row, dict):
        return False
    return any(str(row.get(k) or "").strip() for k in HISTORY_EXTRA_KEYS)


def normalize_venue_name(venue: str) -> str:
    """開催場名を正規化（帯広(ば) → 帯広 など）。マッチング用。"""
    s = str(venue or "").strip()
    if not s or s == "開催地不明":
        return s
    s = re.sub(r"[（(][^）)]*[）)]", "", s).strip()
    aliases = {"帯広ば": "帯広", "帯廣": "帯広", "ひめじ": "姫路"}
    if s in aliases:
        return aliases[s]
    if s in _VENUE_NAME_SET:
        return s
    for name in sorted(_VENUE_NAME_SET, key=len, reverse=True):
        if s.startswith(name) or name in s:
            return name
    return s


def _today_jst_date() -> date:
    return datetime.now(JST).date()


def _resolve_venue(meta: dict, title: str) -> str:
    """race_id の会場コードを正とし、不明時のみタイトルから補完。"""
    id_venue = str(meta.get("venue") or "").strip()
    if id_venue and id_venue != "開催地不明":
        return normalize_venue_name(id_venue)
    vm = re.search(r"\d{4}年\d{1,2}月\d{1,2}日\s+(\S+?)\d+R", title or "")
    if vm:
        return normalize_venue_name(vm.group(1)) or "開催地不明"
    return "開催地不明"

# NAR 券種 HTML type コード
_NAR_ODDS_TYPE = {
    1: "b1",  # 単勝・複勝
    4: "b4",  # 馬連
    5: "b5",  # ワイド
    7: "b7",  # 三連複
    8: "b8",  # 三連単
}


def infer_source(race_id: str) -> str:
    """race_id の会場コードから jra / nar を推定。"""
    s = str(race_id).strip()
    if re.fullmatch(r"\d{12}", s):
        code = s[4:6]
        if code in NAR_VENUE_CODES:
            return "nar"
        if code in JRA_VENUE_CODES:
            return "jra"
        # 11以降は地方寄り（帯広・季節開催など）
        try:
            if int(code) >= 30:
                return "nar"
        except Exception:
            pass
    return "jra"


def base_url(source: str = "jra") -> str:
    return NAR_BASE if source == "nar" else BASE


RACE_CARD_CACHE = Path("data/cache/race_cards")
_GRADE_BY_ICON = {
    "Icon_GradeType1": "GⅠ",
    "Icon_GradeType2": "GⅡ",
    "Icon_GradeType3": "GⅢ",
}
_SURFACE_BY_MARK = {"芝": "芝", "ダ": "ダート", "障": "障害"}


def parse_race_list_cards(html: str) -> dict[str, dict]:
    """race_list_sub のHTMLから race_id → レース名など。発走時刻は捨てる。"""
    soup = BeautifulSoup(html or "", "lxml")
    out: dict[str, dict] = {}
    for a in soup.select("a[href*='race_id=']"):
        m = re.search(r"race_id=(\d{12})", a.get("href") or "")
        title = a.select_one(".ItemTitle")
        name = title.get_text(strip=True) if title else ""
        if not m or not name or m.group(1) in out:
            continue
        surface = ""
        distance = ""
        long_el = a.select_one(".RaceList_ItemLong")
        if long_el:
            dm = re.search(r"(芝|ダ|障)\s*(\d+)", long_el.get_text(" ", strip=True))
            if dm:
                surface = _SURFACE_BY_MARK.get(dm.group(1), "")
                distance = dm.group(2)
        heads = ""
        num_el = a.select_one(".RaceList_Itemnumber")
        if num_el:
            hm = re.search(r"(\d+)", num_el.get_text(" ", strip=True))
            if hm:
                heads = hm.group(1)
        grade = ""
        icon = a.select_one(".Icon_GradeType")
        if icon:
            classes = set(icon.get("class") or [])
            for key, label in _GRADE_BY_ICON.items():
                if key in classes:
                    grade = label
                    break
        out[m.group(1)] = {
            "name": name,
            "surface": surface,
            "distance": distance,
            "heads": heads,
            "grade": grade,
        }
    return out


def cached_race_list_cards(yyyymmdd: str, source: str = "jra") -> dict:
    """開催日のレース名。取れた結果だけ data/cache に残し、失敗時は空。"""
    day = re.sub(r"\D", "", str(yyyymmdd or ""))[:8]
    if len(day) != 8:
        return {}
    src = "nar" if str(source or "").lower() == "nar" else "jra"
    path = RACE_CARD_CACHE / f"{src}_{day}.json"
    if path.exists() and path.stat().st_size > 2:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return data
        except Exception:
            pass
    url = f"{base_url(src)}/top/race_list_sub.html?kaisai_date={day}"
    try:
        r = requests.get(
            url,
            timeout=8,
            headers={
                "User-Agent": _BROWSER_UA,
                "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
            },
        )
        r.raise_for_status()
        if not r.encoding or r.encoding.lower() == "iso-8859-1":
            r.encoding = "utf-8"
        cards = parse_race_list_cards(r.text or "")
    except Exception as e:
        print(f"[race-cards] 取得失敗 source={src} date={day} err={type(e).__name__}: {e}", flush=True)
        return {}
    if not cards:
        return {}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cards, ensure_ascii=False), encoding="utf-8")
    except Exception as e:
        print(f"[race-cards] 保存失敗 {path} err={type(e).__name__}: {e}", flush=True)
    return cards


class NetkeibaClient:
    def __init__(self, sleep: float = 0.25):
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": _BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ja,en-US;q=0.9,en;q=0.8",
            "Cache-Control": "no-cache",
            "Pragma": "no-cache",
        })
        self.sleep = sleep

    def _get(self, url: str, encoding: Optional[str] = None) -> BeautifulSoup:
        # GHA 等で db.netkeiba が 403 を返すことがあるため、403/429/5xx は短い再試行。
        last_err: Exception | None = None
        r = None
        for attempt in range(1, 5):
            try:
                # db 系は Referer を付けると通りやすいことがある
                headers = {}
                if "db.netkeiba.com" in url:
                    headers["Referer"] = "https://db.netkeiba.com/"
                r = self.session.get(url, timeout=40, headers=headers or None)
            except Exception as e:
                last_err = e
                print(
                    f"[netkeiba-api] GET失敗 attempt={attempt}/4 url={url} "
                    f"err={type(e).__name__}: {e}",
                    flush=True,
                )
                time.sleep(min(8.0, self.sleep * (2 ** attempt) + 0.5))
                continue
            code = int(getattr(r, "status_code", 0) or 0)
            if code == 404:
                print(f"[netkeiba-api] 404 Not Found url={url}", flush=True)
                r.raise_for_status()
            if code in (403, 429) or code >= 500:
                print(
                    f"[netkeiba-api] {code} retryable url={url} attempt={attempt}/4",
                    flush=True,
                )
                last_err = requests.HTTPError(f"{code} for url: {url}", response=r)
                # 403 連打は即 BAN を悪化させるので待ちを長めに
                time.sleep(min(20.0, 1.5 * (2 ** attempt) + self.sleep))
                continue
            try:
                r.raise_for_status()
            except Exception as e:
                print(
                    f"[netkeiba-api] HTTP失敗 status={code} url={url} "
                    f"err={type(e).__name__}: {e}",
                    flush=True,
                )
                raise
            break
        else:
            if last_err is not None:
                raise last_err
            raise RuntimeError(f"GET failed url={url}")

        if encoding:
            r.encoding = encoding
        else:
            # db.netkeiba / race.netkeiba とも現状は UTF-8。
            # 旧 euc-jp 強制はレース名・開催場の文字化け原因になる。
            ctype = str(r.headers.get("Content-Type") or "").lower()
            head = (r.content or b"")[:2048].decode("ascii", errors="ignore").lower()
            if "charset=utf-8" in ctype or "charset=utf-8" in head:
                r.encoding = "utf-8"
            elif "charset=euc-jp" in ctype or "charset=euc-jp" in head:
                r.encoding = "euc-jp"
            else:
                r.encoding = r.apparent_encoding or "utf-8"
        # HTML変更っぽい応答を検知
        body = r.text or ""
        code = int(getattr(r, "status_code", 0) or 0)
        if len(body) < 80 or ("<html" not in body.lower() and "race_id" not in body):
            print(
                f"[netkeiba-api] 応答異常(HTML変更の可能性) status={code} "
                f"url={url} len={len(body)} head={body[:120]!r}",
                flush=True,
            )
        time.sleep(self.sleep)
        return BeautifulSoup(body, "lxml")

    def list_race_ids(self, yyyymmdd: str, source: str = "jra") -> list[str]:
        base = base_url(source)
        url = f"{base}/top/race_list_sub.html?kaisai_date={yyyymmdd}"
        try:
            soup = self._get(url)
        except Exception as e:
            print(
                f"[netkeiba-api] {source.upper()} 開催一覧取得失敗 date={yyyymmdd} "
                f"url={url} err={type(e).__name__}: {e}",
                flush=True,
            )
            raise
        # NAR も基本12桁。幅を持たせて拾う
        pat = r"race_id=(\d{12})" if source == "jra" else r"race_id=(\d{8,12})"
        ids = sorted(set(re.findall(pat, str(soup))))
        if source == "nar":
            # 12桁以外は除外（万一のゴミ対策）
            ids = [x for x in ids if len(x) == 12 and infer_source(x) == "nar"]
        if source == "nar" and not ids:
            print(
                f"[netkeiba-api] NAR 開催一覧0件 date={yyyymmdd} url={url}",
                flush=True,
            )
        return ids

    def discover_kaisai_dates(
        self,
        center: Optional[date] = None,
        lookback: int = 28,
        lookahead: int = 14,
        source: str = "jra",
    ) -> list[str]:
        """周辺カレンダーを走査し、レースがある開催日を新しい順で返す。

        center 未指定時は JST の本日（Render UTC でも日付ずれしない）。
        """
        center = center or _today_jst_date()
        found = []
        for offset in range(-lookback, lookahead + 1):
            d = center + timedelta(days=offset)
            key = d.strftime("%Y%m%d")
            try:
                ids = self.list_race_ids(key, source=source)
            except Exception:
                ids = []
            if ids:
                found.append(d.strftime("%Y-%m-%d"))
        return sorted(found, reverse=True)

    def latest_kaisai_date(
        self, center: Optional[date] = None, source: str = "jra"
    ) -> Optional[str]:
        dates = self.discover_kaisai_dates(center=center, source=source)
        return dates[0] if dates else None

    def parse_race_id(self, race_id: str) -> dict:
        m = re.fullmatch(r"(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})", str(race_id))
        if not m:
            return {
                "race_id": race_id,
                "venue": "開催地不明",
                "race_no": None,
                "date": None,
                "source": infer_source(race_id),
            }
        year, venue, a, b, race_no = m.groups()
        src = infer_source(race_id)
        # NAR: YYYY + venue + MMDD + RR / JRA: YYYY + venue + kai + day + RR
        race_date = None
        if src == "nar":
            try:
                race_date = f"{year}-{a}-{b}"
            except Exception:
                race_date = None
        return {
            "race_id": race_id,
            "year": year,
            "venue_code": venue,
            "venue": VENUE_CODES.get(venue, "開催地不明"),
            "race_no": int(race_no),
            "date": race_date,
            "source": src,
        }

    def fetch_entries(self, race_id: str, source: Optional[str] = None) -> list[dict]:
        src = source or infer_source(race_id)
        base = base_url(src)
        url = f"{base}/race/shutuba.html?race_id={race_id}&rf=race_list"
        try:
            soup = self._get(url)
        except Exception as e:
            print(
                f"[netkeiba-api] {src.upper()} 出馬表取得失敗 race_id={race_id} "
                f"url={url} err={type(e).__name__}: {e}",
                flush=True,
            )
            raise
        meta = self.parse_race_id(race_id)
        # タイトルから日付を拾う / 開催地は race_id を正とする
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        dm = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", title)
        race_date = (
            f"{dm.group(1)}-{int(dm.group(2)):02d}-{int(dm.group(3)):02d}"
            if dm
            else meta.get("date")
        )
        venue = _resolve_venue(meta, title)

        rows = []
        for tr in soup.select("tr.HorseList"):
            a = tr.select_one("a[href*='/horse/']")
            if not a:
                # HorseInfo 内テキストだけの場合
                hi = tr.select_one("td.HorseInfo")
                if not hi:
                    continue
                name = hi.get_text(strip=True)
                horse_id = ""
            else:
                name = a.get_text(strip=True)
                hm = re.search(r"/horse/(\d+)", a.get("href", ""))
                horse_id = hm.group(1) if hm else ""

            umaban = tr.select_one("td.Umaban1, td[class*=Umaban]")
            ban = umaban.get_text(strip=True) if umaban else ""
            waku_td = tr.select_one("td[class*=Waku]")
            waku = waku_td.get_text(strip=True) if waku_td else ""
            # 斤量: Txt_C の数値（性齢の次）
            kinryo = ""
            for td in tr.find_all("td"):
                cls = " ".join(td.get("class") or [])
                txt = td.get_text(strip=True)
                if "Jockey_Info" in cls or (cls == "Txt_C" and re.fullmatch(r"\d+(?:\.\d+)?", txt)):
                    if re.fullmatch(r"\d+(?:\.\d+)?", txt):
                        kinryo = txt
                        break
            jockey_td = tr.select_one("td.Jockey")
            jockey = ""
            if jockey_td:
                ja = jockey_td.select_one("a")
                jockey = (ja.get_text(strip=True) if ja else jockey_td.get_text(strip=True))

            odds_td = tr.select_one("td.Txt_R.Popular, td.Popular.Txt_R, td.Popular")
            ninki_td = tr.select_one("td.Popular_Ninki, td.Popular.Txt_C")
            # 単勝オッズは Popular Txt_R、人気は Popular Txt_C（NAR出馬表）
            shutuba_odds = ""
            shutuba_ninki = ""
            pop_cells = tr.select("td.Popular")
            if len(pop_cells) >= 2:
                shutuba_odds = _parse_odds_text(pop_cells[0].get_text(strip=True))
                shutuba_ninki = _num_or_blank(pop_cells[1].get_text(strip=True))
            else:
                shutuba_odds = _parse_odds_text(odds_td.get_text(strip=True) if odds_td else "")
                shutuba_ninki = _num_or_blank(ninki_td.get_text(strip=True) if ninki_td else "")

            name = (name or "").strip()
            ban = (ban or "").strip()
            # 取消・空行・馬番なし重複行はスキップ（馬番欠落のまま残すと後段で潰れる）
            if not name:
                continue
            if not ban or not re.fullmatch(r"\d+", ban):
                continue
            rows.append({
                "race_id": race_id,
                "日付": race_date,
                "レース": meta["race_no"],
                "馬名": name,
                "horse_id": horse_id,
                "馬番": ban,
                "枠": waku,
                "騎手": jockey,
                "斤量": kinryo,
                "開催地": venue,
                "単勝オッズ": shutuba_odds,
                "人気": shutuba_ninki,
                "source": src,
            })
        # 同一馬名が複数ある場合は馬番付きを優先
        uniq = {}
        for r in rows:
            uniq[r["馬名"]] = r
        out = list(uniq.values())
        if not out:
            print(
                f"[netkeiba-api] {src.upper()} 出馬表0頭 race_id={race_id} "
                f"venue={venue} title={title[:80]!r}",
                flush=True,
            )
        return out

    def fetch_odds_api(self, race_id: str, odds_type: int = 1, source: Optional[str] = None) -> dict:
        """オッズ取得。JRAは公式API、NARはHTMLスクレイピング。

        type: 1単勝 2複勝 3枠連 4馬連 5ワイド 6馬単 7三連複 8三連単
        戻り値: {status, updated_at, odds: {key: {...}}}

        JRA注意:
        - `action=init` なしだと status=middle（発売中）のとき data が空で
          reason=result odds empty になる（確定オッズ専用応答）。
        - 発売中のリアルタイム単勝も取るため、必ず action=init を付ける。
        """
        src = source or infer_source(race_id)
        if src == "nar":
            return self._fetch_nar_odds_html(race_id, odds_type)

        # action=init: 発売中(middle)・確定(result)の両方で data.odds が返る
        url = (
            f"{BASE}/api/api_get_jra_odds.html"
            f"?type={odds_type}&race_id={race_id}&action=init"
        )
        r = self.session.get(url, timeout=40)
        r.raise_for_status()
        time.sleep(self.sleep)
        try:
            payload = r.json()
        except Exception:
            print(f"  ⚠️ JRAオッズJSON不正 race_id={race_id} type={odds_type} body={r.text[:240]!r}")
            return {"status": "error", "updated_at": "", "odds": {}}
        status = str(payload.get("status") or "")
        reason = str(payload.get("reason") or "")
        data = payload.get("data") or {}
        if not isinstance(data, dict):
            # 旧挙動: action無しだと middle で data="" になる
            print(
                f"  ⚠️ JRAオッズ空 data race_id={race_id} type={odds_type} "
                f"status={status!r} reason={reason!r} raw={str(payload)[:240]!r}"
            )
            return {"status": status or "empty", "updated_at": "", "odds": {}, "reason": reason}
        updated = str(data.get("official_datetime") or "")
        raw = (data.get("odds") or {}).get(str(odds_type), {}) or {}
        parsed = {}
        for key, vals in raw.items():
            if not isinstance(vals, (list, tuple)) or not vals:
                continue
            odds_val = _parse_odds_text(vals[0])
            odds_hi = _parse_odds_text(vals[1]) if len(vals) > 1 else ""
            ninki = _num_or_blank(vals[2]) if len(vals) > 2 else ""
            entry = {"単勝オッズ" if odds_type == 1 else "オッズ": odds_val, "人気": ninki}
            if odds_type in (2, 5) and odds_hi:
                entry["オッズ下限"] = odds_val
                entry["オッズ上限"] = odds_hi
                # ワイド/複勝は中央値を代表オッズに
                try:
                    lo = float(odds_val); hi = float(odds_hi)
                    entry["オッズ"] = f"{(lo + hi) / 2:.1f}"
                except Exception:
                    entry["オッズ"] = odds_val
            parsed[str(key)] = entry
        if not parsed:
            print(
                f"  ⚠️ JRAオッズ0件 race_id={race_id} type={odds_type} "
                f"status={status!r} reason={reason!r} updated={updated!r} "
                f"odds_keys={list((data.get('odds') or {}).keys())}"
            )
        return {"status": status, "updated_at": updated, "odds": parsed, "reason": reason}

    def _fetch_nar_odds_html(self, race_id: str, odds_type: int) -> dict:
        """NAR オッズHTMLから券種別オッズを抽出。"""
        type_code = _NAR_ODDS_TYPE.get(odds_type)
        if not type_code:
            return {"status": "unsupported", "updated_at": "", "odds": {}}

        if odds_type == 1:
            url = f"{NAR_BASE}/odds/index.html?type=b1&race_id={race_id}"
        else:
            url = f"{NAR_BASE}/odds/index.html?type={type_code}&race_id={race_id}&housiki=c99"

        try:
            soup = self._get(url)
        except Exception:
            return {"status": "error", "updated_at": "", "odds": {}}

        if odds_type == 1:
            return self._parse_nar_win_odds(soup)
        return self._parse_nar_combo_odds(soup, odds_type)

    def _parse_nar_win_odds(self, soup: BeautifulSoup) -> dict:
        tables = soup.select("table.RaceOdds_HorseList_Table")
        if not tables:
            return {"status": "empty", "updated_at": "", "odds": {}}
        # 1つ目=単勝、2つ目=複勝
        # 現行HTML: [枠][馬番(class無し)][印][馬名][Odds]
        parsed = {}
        rows_odds = []
        for tr in tables[0].select("tr"):
            odds_td = tr.select_one("td.Odds")
            if not odds_td:
                continue
            ban = ""
            ban_td = tr.select_one("td.W31")
            if ban_td:
                ban = ban_td.get_text(strip=True)
            if not ban.isdigit():
                for td in tr.find_all("td"):
                    cls = " ".join(td.get("class") or [])
                    txt = td.get_text(strip=True)
                    if cls.startswith("Waku"):
                        continue
                    if (not cls or cls == "W31") and txt.isdigit():
                        ban = txt
                        break
            odds_val = _parse_odds_text(odds_td.get_text(strip=True))
            if not ban.isdigit() or not odds_val:
                continue
            rows_odds.append((int(ban), float(odds_val), odds_val))
        # 人気はオッズ昇順で付与
        rows_odds.sort(key=lambda x: x[1])
        for ninki, (ban, _f, odds_val) in enumerate(rows_odds, 1):
            key = f"{ban:02d}"
            parsed[key] = {"単勝オッズ": odds_val, "人気": str(ninki)}
            parsed[str(ban)] = parsed[key]
        return {
            "status": "ok" if parsed else "empty",
            "updated_at": "",
            "odds": parsed,
        }

    def _parse_nar_combo_odds(self, soup: BeautifulSoup, odds_type: int) -> dict:
        """NAR 馬連/ワイド/三連複/三連単。現行は td.Combi + td.Txt_R 形式。"""
        table = soup.select_one("table.RaceOdds_HorseList_Table")
        if not table:
            return {"status": "empty", "updated_at": "", "odds": {}}
        parsed = {}
        need = 3 if odds_type in (7, 8) else 2
        for tr in table.select("tr"):
            ninki_td = tr.select_one("td.Ninki")
            if not ninki_td:
                continue
            ninki = _num_or_blank(ninki_td.get_text(strip=True))
            if not ninki:
                continue

            # 組合せ: "2 4" / "2 4 10" / "4 2 10"
            combi_txt = ""
            combi_td = tr.select_one("td.Combi")
            if combi_td and "Txt_R" not in " ".join(combi_td.get("class") or []):
                combi_txt = combi_td.get_text(" ", strip=True)
            if not combi_txt:
                for td in tr.find_all("td"):
                    cls = " ".join(td.get("class") or [])
                    txt = td.get_text(" ", strip=True)
                    if cls:
                        continue
                    nums = re.findall(r"\d+", txt)
                    if len(nums) >= need and len(txt) <= 20:
                        combi_txt = txt
                        break
            bans = [int(x) for x in re.findall(r"\d+", combi_txt)]
            if len(bans) < need:
                continue
            if odds_type == 8:
                use = bans[:3]  # 三連単は順序保持
            elif odds_type == 7:
                use = sorted(bans[:3])
            else:
                use = sorted(bans[:2])

            # オッズ: ワイドは "1.8 2.0"、他は単一値
            odds_td = (
                tr.select_one("td.Combi.Txt_R")
                or tr.select_one("td.Txt_R")
                or tr.select_one("td.Name_Odds")
                or tr.select_one("td[class*=Odds]")
            )
            if not odds_td:
                continue
            spans = [s.get_text(strip=True) for s in odds_td.select("span.Odds")]
            raw = " ".join(spans) if spans else odds_td.get_text(" ", strip=True)
            nums = re.findall(r"\d+(?:\.\d+)?", raw.replace(",", ""))
            if odds_type == 5 and len(nums) >= 2:
                lo, hi = nums[0], nums[1]
                try:
                    odds_mid = f"{(float(lo) + float(hi)) / 2:.1f}"
                except Exception:
                    odds_mid = lo
                entry = {
                    "オッズ": odds_mid,
                    "オッズ下限": lo,
                    "オッズ上限": hi,
                    "人気": ninki,
                }
            else:
                odds_val = _parse_odds_text(nums[0] if nums else raw)
                if not odds_val:
                    continue
                entry = {"オッズ": odds_val, "人気": ninki}
            key = "".join(f"{b:02d}" for b in use)
            parsed[key] = entry
        return {
            "status": "ok" if parsed else "empty",
            "updated_at": "",
            "odds": parsed,
        }

    def fetch_win_odds(self, race_id: str, source: Optional[str] = None) -> dict[str, dict]:
        """馬番(str) -> {単勝オッズ, 人気, オッズ更新日時, オッズ状態}"""
        api = self.fetch_odds_api(race_id, 1, source=source)
        out = {}
        for ban, info in api["odds"].items():
            ban_key = str(int(ban)) if str(ban).isdigit() else str(ban).lstrip("0") or "0"
            out[ban_key] = {
                "単勝オッズ": info.get("単勝オッズ", ""),
                "人気": info.get("人気", ""),
                "オッズ更新日時": api.get("updated_at", ""),
                "オッズ状態": api.get("status", ""),
            }
            # zero-padded key も残す
            out[str(ban).zfill(2) if str(ban).isdigit() else str(ban)] = out[ban_key]
        return out

    def fetch_ticket_odds_maps(self, race_id: str, source: Optional[str] = None) -> dict:
        """券種別オッズマップ。キーは馬番ゼロ埋め連結（昇順）。"""
        src = source or infer_source(race_id)
        mapping = {"馬連": 4, "ワイド": 5, "馬単": 6, "三連複": 7, "三連単": 8}
        out = {"updated_at": "", "status": "", "source": src}
        for kind, t in mapping.items():
            try:
                api = self.fetch_odds_api(race_id, t, source=src)
            except Exception:
                out[kind] = {}
                continue
            if api.get("updated_at") and not out["updated_at"]:
                out["updated_at"] = api["updated_at"]
            if api.get("status"):
                out["status"] = api["status"]
            table = {}
            for key, info in (api.get("odds") or {}).items():
                odds = info.get("オッズ") or info.get("単勝オッズ") or ""
                table[str(key)] = odds
            out[kind] = table
        return out

    def fetch_results(self, race_id: str, source: Optional[str] = None) -> dict[str, str]:
        """馬名 -> 着順"""
        detail = self.fetch_result_detail(race_id, source=source or infer_source(race_id))
        return {r["馬名"]: r["着順"] for r in detail.get("horses", []) if r.get("着順")}

    def fetch_result_detail(self, race_id: str, source: str = "jra") -> dict:
        """着順・人気・確定オッズ・払戻を一括取得。

        戻り値:
          {
            race_id, date, venue, race_no, source,
            horses: [{馬名, 馬番, 着順, 人気, 確定オッズ}, ...],
            payouts: [{bet_type, combination, payout, ninki}, ...],
          }
        """
        src = source or infer_source(race_id)
        base = base_url(src)
        url = f"{base}/race/result.html?race_id={race_id}"
        soup = self._get(url)
        meta = self.parse_race_id(race_id)
        title = soup.title.get_text(" ", strip=True) if soup.title else ""
        dm = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", title)
        race_date = (
            f"{dm.group(1)}-{int(dm.group(2)):02d}-{int(dm.group(3)):02d}" if dm else meta.get("date")
        )
        venue = _resolve_venue(meta, title)

        horses = []
        # NAR: Result_Num 行が本体。JRA: HorseList。混在時は Result_Num を優先。
        rows = [
            tr for tr in soup.select("table.RaceTable01 tr")
            if tr.select_one("td.Result_Num")
        ]
        if not rows:
            rows = soup.select("table.RaceTable01 tr.HorseList") or soup.select("tr.HorseList")
        for tr in rows:
            table = tr.find_parent("table")
            table_cls = " ".join((table.get("class") if table else None) or [])
            if table_cls and "RaceTable01" not in table_cls:
                continue
            tds = tr.find_all("td")
            if len(tds) < 4:
                continue

            finish_td = tr.select_one("td.Result_Num")
            finish = finish_td.get_text(strip=True) if finish_td else tds[0].get_text(strip=True)

            a = tr.select_one("a[href*='/horse/']")
            if a:
                name = a.get_text(strip=True)
            else:
                hi = tr.select_one("td.Horse_Info")
                name = hi.get_text(strip=True) if hi else ""
            if not name:
                continue

            # 馬番: Num.Waku（枠クラスを持たない方）または 3列目
            ban = ""
            ban_td = None
            for td in tr.select("td.Num"):
                cls = " ".join(td.get("class") or [])
                # Waku7 のような枠セルは除外し、素の Waku / Num を取る
                if re.search(r"Waku\d", cls):
                    continue
                ban_td = td
                break
            if ban_td is None and len(tds) > 2:
                ban_td = tds[2]
            ban = ban_td.get_text(strip=True) if ban_td else ""
            if not str(ban).isdigit():
                for td in tds:
                    cls = " ".join(td.get("class") or [])
                    if "Txt_C" in cls and "Num" in cls:
                        cand = td.get_text(strip=True)
                        if cand.isdigit():
                            ban = cand
                            break

            # 人気・単勝オッズは Odds クラスの並び（人気 → オッズ）
            odds_cells = [
                td.get_text(strip=True)
                for td in tds
                if "Odds" in " ".join(td.get("class") or [])
            ]
            ninki = _num_or_blank(odds_cells[0]) if odds_cells else ""
            kakutei = _parse_odds_text(odds_cells[1]) if len(odds_cells) > 1 else ""
            if not finish.isdigit() or not str(ban).isdigit():
                continue
            horses.append({
                "馬名": name,
                "馬番": str(int(ban)),
                "着順": finish,
                "人気": ninki,
                "確定オッズ": kakutei,
            })

        payouts = _parse_payout_tables(soup)
        return {
            "race_id": str(race_id),
            "date": race_date,
            "venue": venue,
            "race_no": meta.get("race_no"),
            "source": src,
            "horses": horses,
            "payouts": payouts,
        }

    def fetch_horse_history(
        self,
        horse_id: str,
        use_cache: bool = True,
        cache_only: bool = False,
    ) -> list[dict]:
        cache_path = CACHE / f"{horse_id}.json"
        if use_cache and cache_path.exists():
            try:
                cached = normalize_history_rows(
                    json.loads(cache_path.read_text(encoding="utf-8"))
                )
                # 空配列キャッシュは毒（一度失敗すると永久に空履歴→指数~36）。
                # 中身があるときだけキャッシュヒットとみなす。
                if cached:
                    return cached
            except Exception:
                pass
        if cache_only:
            # Render Free 等: ネット履歴取得を省略（空履歴でスコア継続）
            return []
        url = f"{DB}/horse/result/{horse_id}/"
        # UTF-8（meta charset）。euc-jp 強制は文字化けする
        soup = self._get(url)
        table = soup.select_one("table.db_h_race_results") or soup.select_one("table")
        hist = []
        if table:
            headers = [th.get_text(strip=True) for th in table.select("tr")[0].find_all(["th", "td"])] if table.select("tr") else []
            extra_idx = _history_extra_indexes(headers)
            for tr in table.select("tr")[1:]:
                cells = [td.get_text(strip=True) for td in tr.find_all("td")]
                if len(cells) < 12:
                    continue
                # 標準レイアウト: 日付,開催,天気,R,レース名,...,頭数,枠番,馬番,オッズ,人気,着順,...
                row = {
                    "年月日": cells[0].replace("/", "-") if cells[0] else "",
                    "場": cells[1],
                    "レース": cells[3] if len(cells) > 3 else "",
                    "レース名": cells[4] if len(cells) > 4 else "",
                    "頭数": cells[6] if len(cells) > 6 else "",
                    "人気": cells[10] if len(cells) > 10 else "",
                    "着順": cells[11] if len(cells) > 11 else "",
                    "騎手": cells[12] if len(cells) > 12 else "",
                    "斤量": cells[13] if len(cells) > 13 else "",
                    "距離": cells[14] if len(cells) > 14 else "",
                    "馬場": cells[2] if len(cells) > 2 else "",
                }
                # 距離列がずれる場合のフォールバック
                if not re.search(r"(芝|ダ|障)", str(row["距離"])):
                    for c in cells:
                        if re.match(r"^(芝|ダ|障)\d+", c):
                            row["距離"] = c
                            break
                for key, idx in extra_idx.items():
                    if 0 <= idx < len(cells):
                        row[key] = cells[idx]
                hist.append(normalize_history_row(row))
        if hist:
            cache_path.write_text(json.dumps(hist, ensure_ascii=False), encoding="utf-8")
        else:
            # 空結果はキャッシュしない。既存の空ファイルも削除して再取得を許す。
            try:
                if cache_path.exists():
                    cache_path.unlink()
            except Exception:
                pass
        return hist

    def past_five_for_score(self, history: list[dict], before_date: str) -> dict:
        """対象日より前の直近5走の着順/人気/場/レース名を score 用列に変換。"""
        target = _history_date_iso(before_date)
        past = []
        for h in history:
            # 年月日が「2026年11月28日」形式だと文字列比較で全部スキップされるため ISO に正規化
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
                # 文字化けした場・レース名は空にする（旧 euc-jp 強制の残骸対策）
                def _safe(v: object) -> str:
                    s = str(v or "").strip()
                    if not s or "\ufffd" in s or "�" in s:
                        return ""
                    return s
                out[f"場{i}"] = _safe(row.get("場"))
                out[f"レース名{i}"] = _safe(row.get("レース名"))
                out[f"タイム{i}"] = _safe(row.get("タイム"))
                out[f"着差{i}"] = _safe(row.get("着差"))
                out[f"馬場{i}"] = _safe(row.get("馬場"))
            else:
                out[f"着順{i}"] = ""
                out[f"人気{i}"] = ""
                out[f"場{i}"] = ""
                out[f"レース名{i}"] = ""
                out[f"タイム{i}"] = ""
                out[f"着差{i}"] = ""
                out[f"馬場{i}"] = ""
        return out


def _history_date_iso(value) -> str:
    """戦績日付を YYYY-MM-DD に正規化。比較用（空なら ''）。"""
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


def _parse_yen(text: str) -> Optional[int]:
    s = str(text).replace(",", "").replace("円", "").strip()
    m = re.search(r"\d+", s)
    return int(m.group(0)) if m else None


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
                # 単勝/複勝は div 並び
                nums = [
                    d.get_text(strip=True)
                    for d in result_td.select("div")
                    if d.get_text(strip=True).isdigit()
                ]
                if bet_type == "複勝":
                    combos = nums[:]  # 各馬番を個別扱い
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

            # 単一組合せ券種
            if combos:
                out.append({
                    "bet_type": bet_type,
                    "combination": combos[0],
                    "payout": pays[0] if pays else None,
                    "ninki": ninkis[0] if ninkis else "",
                })
    return out


def venue_from_netkeiba_id(race_id: str) -> str:
    m = re.fullmatch(r"(\d{4})(\d{2})\d{6}", str(race_id))
    if m:
        return VENUE_CODES.get(m.group(2), "開催地不明")
    return "開催地不明"
