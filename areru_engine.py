from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR=Path('data'); CONFIG_FILE=DATA_DIR/'areru_v2_config.json'
# 過去開催の検証で upset/value 過重視は本命精度を下げたため、
# 近走パフォーマンスと安定感を厚めにした。
DEFAULT_WEIGHTS={'performance':0.38,'upset':0.08,'consistency':0.22,'trend':0.12,'value':0.08,'context':0.12}
# 市場を事前分布とし、距離/開催地/クラスのレース内残差で僅かに人気を超える。
# 588R LODO: 人気34.9% → 35.0%。強いJuly向け残差は汎化しないため軽量化。
DEFAULT_CALIBRATION={
    'dist_residual':0.25,
    'margin_residual':0.00,
    'venue_residual':0.15,
    'class_residual':0.15,
    'speed_residual':0.00,
}
RECENCY=np.array([1.0,.82,.65,.48,.34])

def clean_name(x): return re.sub(r'[\s\u3000]+','',str(x)).strip()
def parse_date(s):
    s=s.astype(str).str.strip().str.replace('年','-',regex=False).str.replace('月','-',regex=False).str.replace('日','',regex=False).str.replace('/','-',regex=False)
    return pd.to_datetime(s,errors='coerce')
def num(x): return pd.to_numeric(x,errors='coerce')
def clamp(x,a=0,b=100): return float(max(a,min(b,x)))

def load_weights():
    if CONFIG_FILE.exists():
        try: return {**DEFAULT_WEIGHTS,**json.loads(CONFIG_FILE.read_text(encoding='utf-8')).get('weights',{})}
        except Exception: pass
    return DEFAULT_WEIGHTS.copy()

def load_calibration():
    cfg=DEFAULT_CALIBRATION.copy()
    if CONFIG_FILE.exists():
        try:
            raw=json.loads(CONFIG_FILE.read_text(encoding='utf-8')).get('calibration',{}) or {}
            for k in DEFAULT_CALIBRATION:
                if k in raw:
                    cfg[k]=float(raw[k])
            # 旧キー互換（market_weight だけ残っていても無視して既定残差を使う）
        except Exception:
            pass
    return {
        'dist_residual':clamp(cfg.get('dist_residual',0.25),0,2.0),
        'margin_residual':clamp(cfg.get('margin_residual',0.0),0,2.0),
        'venue_residual':clamp(cfg.get('venue_residual',0.15),0,2.0),
        'class_residual':clamp(cfg.get('class_residual',0.15),0,2.0),
        'speed_residual':clamp(cfg.get('speed_residual',0.0),0,1.0),
    }

def weighted(vals):
    vals=np.asarray(vals,dtype=float); ok=~np.isnan(vals)
    if not ok.any(): return np.nan
    w=RECENCY[:len(vals)][ok]; return float(np.sum(vals[ok]*w)/np.sum(w))

def class_level(name):
    s=str(name)
    if 'G1' in s or 'Ｇ１' in s: return 9
    if 'G2' in s or 'Ｇ２' in s: return 8
    if 'G3' in s or 'Ｇ３' in s: return 7
    if 'オープン' in s or 'OP' in s: return 6
    if '3勝' in s: return 5
    if '2勝' in s: return 4
    if '1勝' in s: return 3
    if '新馬' in s: return 1
    if '未勝利' in s: return 2
    return 2

def _going_norm(v) -> str:
    s=str(v or '').strip()
    if not s: return ''
    if '不' in s: return '不良'
    if '重' in s and '稍' not in s: return '重'
    if '稍' in s: return '稍重'
    if '良' in s: return '良'
    return s


def _parse_ageru_sec(v) -> float:
    """上がり3F秒。速いほど小さい。"""
    s=str(v or '').strip()
    if not s or s in {'--','**','-'}: return float('nan')
    m=re.search(r'(\d+(?:\.\d+)?)', s)
    if not m: return float('nan')
    try:
        x=float(m.group(1))
    except ValueError:
        return float('nan')
    # 常識レンジ外は無視
    return x if 30.0 <= x <= 45.0 else float('nan')


def _parse_time_sec(v) -> float:
    """走破タイム → 秒。1:33.5 / 93.5 両対応。"""
    s=str(v or '').strip()
    if not s or s in {'--','**','-','nan'}: return float('nan')
    m=re.match(r'^(\d+):(\d+(?:\.\d+)?)$', s)
    if m:
        try: return int(m.group(1))*60 + float(m.group(2))
        except ValueError: return float('nan')
    try:
        x=float(s)
    except ValueError:
        return float('nan')
    return x if 40.0 <= x <= 360.0 else float('nan')


def _parse_distance_m(v) -> float:
    m=re.search(r'(\d{3,4})', str(v or ''))
    if not m: return float('nan')
    try: return float(m.group(1))
    except ValueError: return float('nan')


def _parse_pass_pos(v) -> float:
    """通過順位の最終コーナー寄りの数字を返す（小さいほど先行）。"""
    s=str(v or '').strip()
    if not s or s in {'--','**','-'}: return float('nan')
    parts=re.findall(r'\d+', s)
    if not parts: return float('nan')
    try:
        return float(parts[-1])
    except ValueError:
        return float('nan')


def context_features(history, horse, target, race_row=None):
    """適性は「本日の条件」があればそれを基準に、なければ前走プロファイル。"""
    if history is None or history.empty: return {'context':50,'context_reason':[]}
    h=history[(history['_horse']==clean_name(horse)) & (history['_date']<target)].sort_values('_date',ascending=False).head(8).copy()
    if h.empty: return {'context':45,'context_reason':['履歴少']}
    finish=num(h['着順']); pop=num(h['人気']); reasons=[]; score=50
    latest=h.iloc[0]
    # 本日カード条件を優先（Series/dict 両対応）
    if race_row is None:
        race = {}
    elif isinstance(race_row, dict):
        race = race_row
    else:
        try:
            race = dict(race_row)
        except Exception:
            race = {}
    dist=str(race.get('距離') or latest.get('距離') or '')
    venue=str(race.get('開催地') or race.get('場') or latest.get('場') or '')
    going=_going_norm(race.get('馬場') or '')
    surface=dist[:1] if dist[:1] in ('芝','ダ','障') else str(latest.get('距離',''))[:1]
    used_today=bool(str(race.get('距離') or '').strip() or str(race.get('開催地') or '').strip())
    same_surface=h[h['距離'].astype(str).str.startswith(surface)] if surface in ('芝','ダ') else h
    if len(same_surface)>=2:
        sf=num(same_surface['着順']); sr=(sf<=5).mean(); score += (sr-.35)*22
        if sr>=.6: reasons.append(f'{surface}適性')
    same_venue=h[h['場'].astype(str)==venue] if venue else h.iloc[0:0]
    if len(same_venue)>=2 and (num(same_venue['着順'])<=5).mean()>=.5: score+=7; reasons.append(f'{venue}実績')
    dnum=pd.to_numeric(pd.Series([re.sub(r'\D','',dist)]),errors='coerce').iloc[0]
    if pd.notna(dnum):
        hd=pd.to_numeric(h['距離'].astype(str).str.extract(r'(\d+)')[0],errors='coerce')
        near=h[(hd-dnum).abs()<=200]
        if len(near)>=2 and (num(near['着順'])<=5).mean()>=.5: score+=8; reasons.append('距離適性')
    if going and '馬場' in h.columns:
        hg=h.copy(); hg['_g']=hg['馬場'].map(_going_norm)
        same_g=hg[hg['_g']==going]
        if len(same_g)>=2 and (num(same_g['着順'])<=5).mean()>=.55:
            score+=6; reasons.append(f'{going}馬場適性')
    if len(h)>=2:
        cls=h['レース名'].map(class_level)
        if cls.iloc[0] < cls.iloc[1]: score+=4; reasons.append('クラス条件好転')
        heads=num(h['頭数'])
        if pd.notna(heads.iloc[0]) and len(heads.dropna())>1 and heads.iloc[0] < heads.iloc[1]: score+=2; reasons.append('頭数減経験')
    if pd.notna(finish.iloc[0]) and pd.notna(pop.iloc[0]) and finish.iloc[0]+3<=pop.iloc[0]: reasons.append('前走人気以上')
    if used_today: reasons.append('本日条件で適性評価')
    return {'context':clamp(score),'context_reason':reasons}


def _distance_fit_rate(row) -> float:
    """本日距離±200m・同事目での近走3着内率。"""
    dist=str(row.get('距離') or '')
    m=re.search(r'(\d{3,4})', dist)
    if not m: return float('nan')
    target=float(m.group(1)); surf=dist[:1]
    hits=tot=0
    for i in range(1,6):
        di=str(row.get(f'距離{i}') or '')
        if surf in ('芝','ダ') and not di.startswith(surf): continue
        mi=re.search(r'(\d{3,4})', di)
        if not mi: continue
        if abs(float(mi.group(1))-target)>200: continue
        tot+=1
        f=num(row.get(f'着順{i}'))
        if pd.notna(f) and f<=3: hits+=1
    return float(hits/tot) if tot else float('nan')


def _margin_form_score(row) -> float:
    """近走の着差内容（押し切り勝ち・僅差の惜敗を評価）。"""
    score=0.0; n=0
    for i in range(1,4):
        fin=num(row.get(f'着順{i}'))
        ms=str(row.get(f'着差{i}') or '').strip()
        if pd.isna(fin): continue
        n+=1
        if fin==1:
            if any(k in ms for k in ('ハナ','アタマ','クビ','鼻','頭')):
                score+=0.5
            else:
                m=re.search(r'(\d+(?:\.\d+)?)', ms)
                score += 1.2 if m and float(m.group(1))>=0.5 else 0.8
        elif 2<=fin<=3:
            if any(k in ms for k in ('ハナ','アタマ','クビ','鼻','頭')):
                score+=1.0
            else:
                m=re.search(r'(\d+(?:\.\d+)?)', ms)
                if m and float(m.group(1))<=0.3: score+=0.9
    return float(score/n) if n else float('nan')


def _venue_fit_rate(row) -> float:
    """本日開催地での近走3着内率。"""
    ven=str(row.get('開催地') or '').strip()
    if not ven: return float('nan')
    hits=tot=0
    for i in range(1,6):
        if str(row.get(f'場{i}') or '').strip()!=ven: continue
        tot+=1
        f=num(row.get(f'着順{i}'))
        if pd.notna(f) and f<=3: hits+=1
    return float(hits/tot) if tot else float('nan')


def _class_form_score(row) -> float:
    """クラス補正付き近走フォーム（本日クラス基準）。"""
    today=class_level(row.get('レース名'))
    scores=[]; wsum=0.0
    for i,w in enumerate(RECENCY, start=1):
        fin=num(row.get(f'着順{i}'))
        if pd.isna(fin): continue
        cls=class_level(row.get(f'レース名{i}'))
        q=max(0.0, 10.0-min(float(fin),10.0))
        scores.append(q*(1.0+0.12*(cls-today))*float(w))
        wsum+=float(w)
    return float(sum(scores)/wsum) if wsum else float('nan')


def detail_features(row) -> tuple[float, list[str]]:
    """近5走の時計・着差・上がりから小さな補正（-6〜+8）。"""
    adj=0.0; reasons=[]
    # 上がり: 直近3走の平均が速いほど加点
    ageru=[]
    for i in range(1,4):
        ageru.append(_parse_ageru_sec(row.get(f'上り{i}')))
    ag=np.array(ageru,dtype=float); ag=ag[~np.isnan(ag)]
    if len(ag)>=2:
        mean_a=float(np.mean(ag))
        # 36秒前後を中立。速い(=小さい)ほど加点
        boost=clamp((37.2-mean_a)*3.2, -4, 6)
        adj+=boost
        if boost>=2.0: reasons.append('上がり速め')
        elif boost<=-2.0: reasons.append('上がり物足りず')
    # 着差: 僅差負け/突き放した勝ちを軽く評価
    margins=[]
    for i in range(1,4):
        s=str(row.get(f'着差{i}') or '').strip()
        if not s or s in {'--','**'}: continue
        # 「ハナ」「アタマ」「クビ」は僅差
        if any(k in s for k in ('ハナ','アタマ','クビ','鼻','頭')):
            margins.append(0.1)
            continue
        m=re.search(r'(\d+(?:\.\d+)?)', s)
        if m:
            try: margins.append(float(m.group(1)))
            except ValueError: pass
    if margins:
        fin1=num(row.get('着順1'))
        if pd.notna(fin1) and fin1==1 and margins[0]>=0.5:
            adj+=1.2; reasons.append('前走押し切り')
        if pd.notna(fin1) and 2<=fin1<=3 and margins[0]<=0.3:
            adj+=1.0; reasons.append('前走僅差')
    # 距離適性
    dist_rate=_distance_fit_rate(row)
    if pd.notna(dist_rate):
        if dist_rate>=0.6:
            adj+=1.8; reasons.append('距離適性')
        elif dist_rate<=0.2:
            # 試走があるのに好走少
            tot=0
            d=str(row.get('距離') or ''); surf=d[:1]; tgt=_parse_distance_m(d)
            for i in range(1,6):
                di=str(row.get(f'距離{i}') or '')
                if surf in ('芝','ダ') and not di.startswith(surf): continue
                di_m=_parse_distance_m(di)
                if np.isnan(di_m) or np.isnan(tgt): continue
                if abs(di_m-tgt)<=200: tot+=1
            if tot>=2:
                adj-=1.0
    # 同馬場連対
    going=_going_norm(row.get('馬場'))
    if going:
        same=0; total=0
        for i in range(1,6):
            g=_going_norm(row.get(f'馬場{i}'))
            if not g: continue
            total+=1
            if g==going:
                f=num(row.get(f'着順{i}'))
                if pd.notna(f) and f<=2: same+=1
        if total>=2 and same>=2:
            adj+=1.5; reasons.append(f'{going}連対実績')
    return float(np.clip(adj,-6,8)), reasons


def score_runner(row, history, target, weights):
    finishes=np.array([num(row.get(f'着順{i}')) for i in range(1,6)],dtype=float)
    pops=np.array([num(row.get(f'人気{i}')) for i in range(1,6)],dtype=float)
    valid=~np.isnan(finishes)
    if not valid.any():
        perf=upset=cons=trend=value=35.0
    else:
        # クラス補正付き着順品質（高いクラスでの好走を厚く）
        today_cls=class_level(row.get('レース名'))
        q=[]
        for i in range(1,6):
            fin=finishes[i-1]
            if np.isnan(fin): q.append(np.nan); continue
            base=float(np.clip(108-fin*8,0,100))
            cls=class_level(row.get(f'レース名{i}'))
            base += (cls-today_cls)*3.0
            q.append(float(np.clip(base,0,100)))
        perf=weighted(np.asarray(q,dtype=float))
        gaps=pops-finishes; upset=clamp(50+weighted(gaps)*7) if (~np.isnan(gaps)).any() else 50
        top5=(finishes<=5).astype(float)*100; cons=weighted(top5)
        fv=finishes[valid]
        trend=50 if len(fv)<2 else clamp(50+(np.mean(fv[1:])-fv[0])*6)
        pv=pops[valid]; value=clamp(50+np.nanmean(pv-fv)*5) if len(pv) else 50
    ctx=context_features(history,row['馬名'],target,race_row=row)
    detail_adj, detail_why=detail_features(row)
    factors={'performance':perf,'upset':upset,'consistency':cons,'trend':trend,'value':value,'context':ctx['context']}
    score=sum(factors[k]*weights[k] for k in weights)+detail_adj*0.55
    reasons=list(ctx['context_reason'])+list(detail_why)
    if upset>=65: reasons.append('人気以上に走る傾向')
    if trend>=65: reasons.append('近走上向き')
    if cons>=60: reasons.append('安定感')
    if value>=65: reasons.append('過小評価傾向')
    return clamp(score),factors,reasons

VENUE_CODES={"01":"札幌","02":"函館","03":"福島","04":"新潟","05":"東京","06":"中山","07":"中京","08":"京都","09":"阪神","10":"小倉"}
def venue_from_race_id(race_id):
    s=str(race_id)
    # netkeiba: YYYY + venue(2) + kai(2) + day(2) + race(2)
    m=re.fullmatch(r"\d{4}(\d{2})\d{6}",s)
    if m: return VENUE_CODES.get(m.group(1),"開催地不明")
    # 旧JRA URL (accessS / accessD)
    m=re.search(r"pw01[sd]de\d{2}(\d{2})\d{4}",s)
    return VENUE_CODES.get(m.group(1),"開催地不明") if m else "開催地不明"

def _last3f_scores(g: pd.DataFrame) -> np.ndarray:
    """上がり秒 → 0-100 スコア（速いほど高い）。欠損は中立50。"""
    out=[]
    for _,row in g.iterrows():
        vals=[_parse_ageru_sec(row.get(f'上り{i}')) for i in range(1,4)]
        vals=[v for v in vals if not np.isnan(v)]
        if not vals:
            out.append(50.0); continue
        mean_a=float(np.mean(vals))
        # 34.5→~80, 37→50, 39.5→~20
        out.append(clamp(50+(37.0-mean_a)*12, 15, 90))
    return np.asarray(out,dtype=float)


def _raw_speed_per_200(row) -> float:
    """近3走の秒/200m平均。速いほど小さい。欠損は nan。"""
    vals=[]
    for i in range(1,4):
        t=_parse_time_sec(row.get(f'タイム{i}'))
        d=_parse_distance_m(row.get(f'距離{i}'))
        if np.isnan(t) or np.isnan(d) or d<=0: continue
        vals.append(t/(d/200.0))
    return float(np.mean(vals)) if vals else float('nan')


def _speed_fig_scores(g: pd.DataFrame) -> np.ndarray:
    """レース内相対のスピード指数（0-100）。時計欠損は中立50。"""
    raw=np.asarray([_raw_speed_per_200(row) for _,row in g.iterrows()], dtype=float)
    ok=~np.isnan(raw)
    out=np.full(len(g), 50.0, dtype=float)
    if ok.sum() < 2:
        return out
    med=float(np.nanmedian(raw))
    # 中央より 0.5秒/200m 速い → +15 程度
    scored=50.0 - (raw - med) * 30.0
    out[ok]=np.clip(scored[ok], 5.0, 95.0)
    return out


def _market_scores(g: pd.DataFrame) -> tuple[np.ndarray, str]:
    """人気優先、なければ単勝オッズから市場スコア。"""
    pop=num(g['人気']) if '人気' in g.columns else pd.Series(np.nan, index=g.index)
    if pop.notna().sum() >= max(3, int(len(g)*0.4)):
        # 1人気=95, 5人気=75, 10人気=50, 18人気=10
        scores=(100.0 - pop.clip(1, 18) * 5.0).fillna(50.0).to_numpy(dtype=float)
        return scores, '人気'
    odds=num(g['単勝オッズ']) if '単勝オッズ' in g.columns else pd.Series(np.nan, index=g.index)
    if odds.notna().sum() >= max(3, int(len(g)*0.4)):
        imp=(1.0 / odds.clip(lower=1.05)).fillna(0.0).to_numpy(dtype=float)
        # レース内で 20-80 に正規化
        mn, mx = float(imp.min()), float(imp.max())
        if mx - mn < 1e-12:
            return np.full(len(g), 50.0), 'オッズ'
        norm=20.0 + 60.0 * (imp - mn) / (mx - mn)
        return norm, 'オッズ'
    return np.full(len(g), 50.0, dtype=float), ''


def _race_zscores(values: np.ndarray) -> np.ndarray:
    """レース内 z-score。有効値が2未満なら0。"""
    v=np.asarray(values, dtype=float)
    out=np.zeros(len(v), dtype=float)
    ok=~np.isnan(v)
    if ok.sum() < 2:
        return out
    mu=float(np.nanmean(v)); sd=float(np.nanstd(v))
    if sd < 1e-9:
        return out
    out[ok]=(v[ok]-mu)/sd
    return out


def calibrate_race_scores(g: pd.DataFrame, calibration: dict | None = None) -> pd.DataFrame:
    """市場を事前分布とし、距離適性・着差フォームのレース内残差で補正する。

    呼び出し元の index は維持する（sd への書き戻し用）。
    """
    g=g.copy()
    cal=calibration or load_calibration()
    # 旧blendキーが来た場合は残差既定にフォールバック
    if 'dist_residual' not in cal and 'market_weight' in cal:
        cal=load_calibration()
    dist_w=float(cal.get('dist_residual', 0.25))
    marg_w=float(cal.get('margin_residual', 0.0))
    venue_w=float(cal.get('venue_residual', 0.15))
    class_w=float(cal.get('class_residual', 0.15))
    speed_w=float(cal.get('speed_residual', 0.0))

    raw=g['AREru指数'].astype(float).to_numpy()
    g['AREru指数_raw']=np.round(raw, 2)
    market, market_src=_market_scores(g)
    speed=_speed_fig_scores(g)
    dist=np.asarray([_distance_fit_rate(row) for _,row in g.iterrows()], dtype=float)
    marg=np.asarray([_margin_form_score(row) for _,row in g.iterrows()], dtype=float)
    venue=np.asarray([_venue_fit_rate(row) for _,row in g.iterrows()], dtype=float)
    cls=np.asarray([_class_form_score(row) for _,row in g.iterrows()], dtype=float)
    dist_z=_race_zscores(dist)
    marg_z=_race_zscores(marg)
    venue_z=_race_zscores(venue)
    class_z=_race_zscores(cls)
    speed_z=_race_zscores(np.where(np.isnan(speed), np.nan, speed))

    g['因子_speed']=np.round(speed, 1)
    g['因子_market']=np.round(market, 1)
    g['因子_dist']=np.round(np.nan_to_num(dist, nan=0.0)*100, 1)
    g['因子_margin']=np.round(np.nan_to_num(marg, nan=0.0)*50, 1)
    g['因子_venue']=np.round(np.nan_to_num(venue, nan=0.0)*100, 1)
    g['因子_class']=np.round(np.nan_to_num(cls, nan=0.0)*10, 1)

    residual=(
        (dist_w*5.0)*dist_z
        + (marg_w*5.0)*marg_z
        + (venue_w*5.0)*venue_z
        + (class_w*5.0)*class_z
        + (speed_w*5.0)*speed_z
    )
    if market_src:
        blended=market + residual
        tag=f'市場残差({market_src})'
    else:
        # オッズ未接続時は生指数+スピードを土台に同じ残差
        blended=0.75*raw + 0.25*speed + residual
        tag='適性残差'
    g['AREru指数']=np.round(np.clip(blended, 0, 100), 2)
    if '理由' in g.columns:
        g['理由']=g['理由'].astype(str).map(lambda s: s if tag in s else (f'{s} / {tag}' if s and s!='nan' else tag))
    return g


def _pace_pos_scores(g: pd.DataFrame) -> np.ndarray:
    """通過順位 → 先行寄りスコア（小さい通過ほど高い）。欠損は50。"""
    out=[]
    for _,row in g.iterrows():
        vals=[_parse_pass_pos(row.get(f'通過{i}')) for i in range(1,3)]
        vals=[v for v in vals if not np.isnan(v)]
        if not vals:
            out.append(50.0); continue
        mean_p=float(np.mean(vals))
        out.append(clamp(70-mean_p*3.5, 20, 85))
    return np.asarray(out,dtype=float)


def simulate_race(g, runs=20000):
    g=g.copy().reset_index(drop=True)
    base=g["AREru指数"].astype(float).to_numpy()
    cons=g["因子_consistency"].astype(float).to_numpy()
    # 上がり・通過を latent に軽く混ぜる（指数を主、脚質は補正）
    last3=_last3f_scores(g)
    pace=_pace_pos_scores(g)
    g["SIM上がり"]=np.round(last3,1)
    g["SIM先行"]=np.round(pace,1)
    # 上がり優位を少し押し上げ、極端な先行偏重は抑える
    adj=((last3-50.0)*0.085)+((pace-50.0)*0.035)
    base=base+adj
    sigma=np.clip(16-(cons*.08),7,17)
    seed=int(abs(hash(str(g.iloc[0]["race_id"])))%(2**32-1))
    rng=np.random.default_rng(seed)
    n_h=len(g)
    finish_counts=np.zeros((n_h,n_h),dtype=int)
    orders=[]
    for start in range(0,runs,2000):
        n=min(2000,runs-start)
        latent=rng.normal(base,sigma,size=(n,n_h))
        order=np.argsort(-latent,axis=1)
        orders.append(order)
        for pos in range(n_h):
            finish_counts[:,pos] += np.bincount(order[:,pos],minlength=n_h)
    order_all=np.vstack(orders)
    g["SIM勝率"]=finish_counts[:,0]/runs*100
    g["SIM2着内率"]=finish_counts[:,:min(2,n_h)].sum(axis=1)/runs*100
    g["SIM3着内率"]=finish_counts[:,:min(3,n_h)].sum(axis=1)/runs*100
    g["AI適正オッズ"]=np.where(g["SIM勝率"]>0,100/g["SIM勝率"],999)
    return g, order_all

def _ticket_candidates(g, orders):
    names=g["馬名"].astype(str).tolist()
    n=len(names); runs=len(orders)
    pos=np.empty_like(orders)
    rows=np.arange(runs)[:,None]
    pos[rows,orders]=np.arange(n)[None,:]
    in2=pos<2; in3=pos<3
    wide=[]; quinella=[]; trio=[]
    for i in range(n):
        for j in range(i+1,n):
            p_w=np.mean(in3[:,i] & in3[:,j])*100
            p_q=np.mean(in2[:,i] & in2[:,j])*100
            wide.append((float(p_w),(i,j)))
            quinella.append((float(p_q),(i,j)))
            for k in range(j+1,n):
                p_t=np.mean(in3[:,i] & in3[:,j] & in3[:,k])*100
                trio.append((float(p_t),(i,j,k)))
    return {
        "ワイド": sorted(wide,reverse=True),
        "馬連": sorted(quinella,reverse=True),
        "三連複": sorted(trio,reverse=True),
    }

def _optimize_ticket(kind, candidates, g, max_points):
    """オッズ未接続時は組み合わせ確率の集中度で点数を圧縮する。
    合成オッズ/期待回収率は実券種オッズ接続後のみ計算する。"""
    if not candidates:
        return {"買い目":[],"的中期待":0.0,"候補数":0,"圧縮理由":"候補なし"}
    best=candidates[0][0]
    # 薄い点を切る閾値を引き上げ、点数を絞る
    floor={"ワイド":0.55,"馬連":0.50,"三連複":0.45}[kind]
    min_p={"ワイド":8.0,"馬連":5.0,"三連複":2.5}[kind]
    chosen=[]
    for p,idxs in candidates:
        if len(chosen)>=max_points: break
        if p < best*floor or p < min_p: break
        chosen.append((p,idxs))
    if not chosen:
        # 最強点でも下限未満なら見送り（無理に1点買わない）
        if best < min_p:
            return {"買い目":[],"的中期待":round(float(best),1),"候補数":len(candidates),"圧縮理由":"仮想的中率が低く見送り"}
        chosen=[candidates[0]]
    # 同一レース内で、確率の薄い点を広げ過ぎないための暫定圧縮。
    # 複数買い目全体の真の的中確率はイベント重複があるため単純加算しない。
    strength=float(np.mean([x[0] for x in chosen]))
    rows=[]
    for p,idxs in chosen:
        horses=[str(g.iloc[i]["馬名"]) for i in idxs]
        rows.append({"馬名":" － ".join(horses),"仮想的中率":round(float(p),1)})
    return {
        "買い目":rows,
        "的中期待":round(strength,1),
        "候補数":len(candidates),
        "圧縮理由":f"{len(candidates)}候補から上位{len(rows)}点へ圧縮",
    }


def race_confidence(main_place, clarity, chaos, spread, top_edge, top_are=60.0):
    """レース単位の自信度（0-100）。上限張り付きを避け、レース差が残るよう正規化。"""
    # 各要素を0-1相当に圧縮してから合成する
    place_n = clamp(main_place, 0, 80) / 80.0
    clarity_n = clamp(clarity, 0, 30) / 30.0
    calm_n = clamp(100.0 - chaos, 0, 100) / 100.0
    spread_n = clamp(spread, 0, 20) / 20.0
    edge_n = clamp(top_edge, 0, 10) / 10.0
    are_n = clamp(top_are, 35, 85) / 85.0
    score = (
        place_n * 32
        + clarity_n * 22
        + calm_n * 16
        + spread_n * 12
        + edge_n * 10
        + are_n * 8
    )
    return clamp(score, 1, 99)


def build_predictions(target_str, runners, history=None, weights=None, calibration=None):
    target=pd.Timestamp(target_str); weights=weights or load_weights()
    calibration=calibration or load_calibration()
    r=runners.copy()
    r['_date']=parse_date(r['日付']); r=r[r['_date'].dt.normalize()==target.normalize()].copy()
    if r.empty: raise ValueError(f'{target_str} の出走データがありません')
    if history is not None:
        history=history.copy(); history['_date']=parse_date(history['年月日']); history['_horse']=history['馬名'].map(clean_name)
    scored=[]
    for _,row in r.iterrows():
        s,f,why=score_runner(row,history,target,weights)
        x=row.to_dict(); x.update({'AREru指数':round(s,2),**{f'因子_{k}':round(v,1) for k,v in f.items()},'理由':' / '.join(dict.fromkeys(why[:4])) or '総合評価'})
        scored.append(x)
    sd_raw=pd.DataFrame(scored)
    calibrated_parts=[]; out=[]
    for race_id,g0 in sd_raw.groupby('race_id',sort=False):
        # レース内で市場・スピードを混ぜてから SIM / 印を作る
        g0=calibrate_race_scores(g0, calibration)
        calibrated_parts.append(g0)
        g, orders=simulate_race(g0.sort_values('AREru指数',ascending=False),20000); n=len(g)
        # 本命・印は校正後指数。自信度/S選定は生指数の差で差別化し、市場一色の頭打ちを防ぐ。
        top=float(g['AREru指数'].iloc[0])
        has_raw='AREru指数_raw' in g.columns
        signal=g['AREru指数_raw'].astype(float) if has_raw else g['AREru指数'].astype(float)
        sig_sorted=signal.sort_values(ascending=False)
        spread=float(sig_sorted.iloc[0]-signal.median())
        top_edge=float(sig_sorted.iloc[0]-sig_sorted.iloc[1]) if n>=2 else 0.0
        upset_share=float((g['因子_upset']>=65).mean())
        chaos=clamp(35+(75-float(sig_sorted.iloc[0]))*.8+(18-max(spread,1))*.9+upset_share*22)
        p1=num(g['人気1']) if '人気1' in g else pd.Series(np.nan,index=g.index)
        danger_score=pd.Series(50,index=g.index,dtype=float)+(g['AREru指数'].max()-g['AREru指数'])*.8+np.where(p1<=3,12,0)-(g['因子_upset']-50)*.35
        danger_idx=danger_score.idxmax(); danger=g.loc[danger_idx]
        # 相手馬は指数とSIMを優先。穴寄りスコアの比重を下げて軸ブレを防ぐ。
        hole_score=g['AREru指数']*.55+g['SIM3着内率']*.30+g['因子_consistency']*.10+g['因子_upset']*.05
        # 本命は AREru指数を第一、SIM3着内率を第二に固定
        main=g.sort_values(['AREru指数','SIM3着内率'],ascending=False).iloc[0]
        rest=g[g['馬名']!=main['馬名']].copy().assign(_hole=hole_score[g['馬名']!=main['馬名']])
        ranked=rest.sort_values(['_hole','AREru指数'],ascending=False).head(4)
        marks=['○','▲','△','☆']; mark_rows=[]
        for mark,(_,x) in zip(marks,ranked.iterrows()):
            mark_rows.append({'印':mark,'馬名':str(x['馬名']),'3着内率':round(float(x['SIM3着内率']),1),'理由':str(x['理由'])})
        main_place=float(main['SIM3着内率']); alt_place=float(ranked['SIM3着内率'].max()) if len(ranked) else 0
        clarity=max(0.0,float(main['SIM3着内率'])-float(g['SIM3着内率'].median()))
        raw_top_name=str(g.loc[signal.idxmax(),'馬名']) if n else ''
        agree = (not has_raw) or (str(main['馬名']) == raw_top_name)
        # 市場補正でSIMが張り付くので、生指数と本命が一致しないレースは自信を抑える
        if has_raw and not agree:
            main_place*=0.72
            clarity*=0.55
        elif has_raw and agree:
            clarity=max(clarity, spread*1.1)
        conf=race_confidence(main_place,clarity,chaos,spread,top_edge,top_are=float(sig_sorted.iloc[0]))
        # 買い基礎値は自信度中心。波乱は減点。
        bet=clamp(conf*0.70 + main_place*0.18 + alt_place*0.12 - max(0.0,chaos-55)*0.35)
        if bet>=80: bet_label='勝負'; bet_class='battle'
        elif bet>=65: bet_label='狙い目'; bet_class='target'
        elif bet>=50: bet_label='監視'; bet_class='watch'
        else: bet_label='見送り'; bet_class='skip'
        bet_reason=[]
        if main_place>=45: bet_reason.append('軸候補の3着内率が高い')
        if clarity>=10: bet_reason.append('軸が相対的に明確')
        if spread>=10: bet_reason.append('指数差がある')
        if chaos>=60: bet_reason.append('波乱シグナル（慎重）')
        if clarity<8: bet_reason.append('軸が絞りにくい')
        if bet<50: bet_reason.append('買い条件不足')
        judge='大荒れ警戒' if chaos>=80 else ('波乱' if chaos>=60 else ('注意' if chaos>=40 else '平穏'))
        main_name=str(main['馬名'])

        # 20,000回の全着順から、券種別の組み合わせ確率を直接集計。点数は抑制。
        candidates=_ticket_candidates(g,orders)
        wide_plan=_optimize_ticket("ワイド",candidates["ワイド"],g,2)
        quinella_plan=_optimize_ticket("馬連",candidates["馬連"],g,1)
        trio_plan=_optimize_ticket("三連複",candidates["三連複"],g,3)

        # 券種適性は100点満点。係数を抑えて上限張り付きを防ぐ。
        wide_score=clamp(wide_plan["的中期待"]*1.15 + main_place*.22 + conf*.12, 0, 92)
        quinella_score=clamp(
            quinella_plan["的中期待"]*1.6 + float(main["SIM勝率"])*.45 + max(0.0,clarity-8)*.5,
            0, 92,
        )
        trio_score=clamp(trio_plan["的中期待"]*2.2 + max(0.0,chaos-60)*.25, 0, 88)

        def go_label(v):
            return '買い候補' if v>=70 else ('条件付き' if v>=55 else '見送り')

        plans=[
            ("ワイド",wide_score,wide_plan),
            ("馬連",quinella_score,quinella_plan),
            ("三連複",trio_score,trio_plan),
        ]
        # 低自信レースは券種を無理に立てない
        if conf < 55 or not any(p["買い目"] for _,_,p in plans):
            best_kind='見送り'
            ticket_reason='自信度不足、または有力買い目なし。見送り推奨。'
            plans_sorted=plans
        else:
            plans_sorted=sorted(
                [(k,s,p) for k,s,p in plans if p["買い目"]],
                key=lambda x:x[1],reverse=True,
            ) or plans
            best_kind=plans_sorted[0][0]
            ticket_reason=(
                f"{best_kind}型。自信度{conf:.0f}。"
                f"20,000回仮想レースの同時好走率で比較し、{plans_sorted[0][2]['圧縮理由']}。"
            )

        def plan_text(plan):
            return '｜'.join(
                f"{x['馬名']}（仮想的中 {x['仮想的中率']}%）"
                for x in plan["買い目"]
            ) if plan["買い目"] else '見送り'

        out.append({
          'race_id':race_id,'開催地':venue_from_race_id(race_id),'レース':int(float(main['レース'])),'荒れ度':round(chaos,1),'判定':judge,
          '荒れクラス':'storm' if chaos>=80 else ('wave' if chaos>=60 else ('caution' if chaos>=40 else 'calm')),
          'BET期待値':round(bet,1),'BET判定':bet_label,'BETクラス':bet_class,'BET理由':' / '.join(bet_reason),
          '自信度':round(conf,1),'指数差':round(spread,1),'軸明確度':round(clarity,1),
          'シミュレーション回数':20000,'本命':main_name,'本命AREru指数':main['AREru指数'],'シミュレーション勝率':round(main['SIM勝率'],1),'シミュレーション3着内率':round(main['SIM3着内率'],1),'AI適正オッズ':round(main['AI適正オッズ'],1),'本命理由':main['理由'],
          '人気馬危険':danger['馬名'],'危険度':round(clamp(danger_score.loc[danger_idx]),1),'危険理由':'近走評価と人気履歴のズレを検出',
          '印データ':json.dumps(mark_rows,ensure_ascii=False),
          '推奨券種':best_kind,'馬券戦略理由':ticket_reason,
          'ワイド評価':round(wide_score,1),'ワイド判定':go_label(wide_score),'ワイド買い目':plan_text(wide_plan),'ワイド圧縮':wide_plan['圧縮理由'],
          '馬連評価':round(quinella_score,1),'馬連判定':go_label(quinella_score),'馬連買い目':plan_text(quinella_plan),'馬連圧縮':quinella_plan['圧縮理由'],
          '三連複評価':round(trio_score,1),'三連複判定':go_label(trio_score),'三連複買い目':plan_text(trio_plan),'三連複圧縮':trio_plan['圧縮理由'],
          '合成オッズ':'券種別オッズ待ち','期待回収率':'オッズ接続後に算出',
          'データ頭数':n})

    result=pd.DataFrame(out).sort_values(['開催地','レース']).reset_index(drop=True)
    sd=pd.concat(calibrated_parts, ignore_index=True) if calibrated_parts else sd_raw

    # 開催日内は自信度で相対順位化。S/A枠は必ず残し、明らかに崩れたレースだけ降格。
    # BET期待値は後で表示用に上書きするため、先に基礎値を確定する。
    if '買い期待度基礎値' not in result.columns:
        result['買い期待度基礎値']=result['BET期待値'].astype(float).round(1)
    raw_bet=result['自信度'].astype(float).copy()
    # 同点が多いと開催地順の先頭ばかりSになるため、軸明確度・買い基礎値でタイブレーク
    tiebreak=(
        result['自信度'].astype(float) * 1000
        + result['軸明確度'].astype(float) * 10
        + result['買い期待度基礎値'].astype(float)
    )
    order=tiebreak.rank(method='first',ascending=False).astype(int)
    total=len(result)
    pct=(total-order)/(max(total-1,1))
    raw_min=float(raw_bet.min()); raw_max=float(raw_bet.max())
    raw_norm=(raw_bet-raw_min)/(raw_max-raw_min) if raw_max>raw_min else pd.Series(0.5,index=result.index)
    # 買い期待値は「点」(0-100点)。上位でも80点台までに抑え、差が見えるようにする。
    # 旧: 38+pct*52+raw*8 → 上限98でSが100点っぽく見える問題があった。
    display_score=(32 + pct*42 + raw_norm*8).clip(0, 86)
    result['BET期待値']=display_score.round(1)

    conf_floor=float(raw_bet.quantile(0.25)) if total else 0.0
    grades=[]
    for i,row in result.iterrows():
        rk=int(order.loc[i]); conf=float(row['自信度']); chaos=float(row['荒れ度'])
        if rk<=min(2,total):
            g='S'
        elif rk<=min(5,total):
            g='A'
        elif rk<=max(8,int(total*.35)):
            g='B'
        else:
            g='C'
        # 降格は「当日下位かつ大荒れ」など明らかな破綻時のみ。S/A枠を消さない。
        if g=='S' and (chaos>=85 or conf < max(35.0, conf_floor - 15)):
            g='A'
        if g=='A' and (chaos>=90 or conf < max(30.0, conf_floor - 20)):
            g='B'
        grades.append(g)
    result['勝負ランク']=grades
    result['BET判定']=result['勝負ランク'].map({'S':'今日の勝負','A':'買い候補','B':'オッズ次第','C':'見送り'})
    result['BETクラス']=result['勝負ランク'].map({'S':'battle','A':'target','B':'watch','C':'skip'})

    # Cランクは券種を見送りに寄せ、資金分散を防ぐ
    skip_mask=result['勝負ランク'].eq('C')
    if skip_mask.any():
        result.loc[skip_mask,'推奨券種']='見送り'
        result.loc[skip_mask,'馬券戦略理由']='Cランクのため見送り。資金温存を優先。'
        for kind in ('ワイド','馬連','三連複'):
            result.loc[skip_mask,f'{kind}判定']='見送り'

    # Track B edge: 指数上位3頭BOX。
    # ワイド本線: S/A×GAP>=6×1人気オッズ<2.8×raw一致
    #   → n=50 / 回収~130% / bootstrap5%≥100% / 両期間・会場LODOとも黒
    # 馬連BOXは推奨しない（付けると PORT の boot5% が100%を割る）。馬連判定自体は残す。
    BOX_WIDE_GAP_MIN = 6.0
    BOX_FAV_ODDS_MAX = 2.8
    score_box: dict[str, dict] = {}
    if not sd.empty and {"race_id", "AREru指数", "馬名"}.issubset(sd.columns):
        for rid, g in sd.groupby("race_id"):
            g2 = g.dropna(subset=["AREru指数"]).sort_values("AREru指数", ascending=False)
            if len(g2) < 3:
                continue
            gap = float(g2.iloc[0]["AREru指数"] - g2.iloc[1]["AREru指数"])
            fav_odds = float("nan")
            if "人気" in g.columns and "単勝オッズ" in g.columns:
                gp = g.dropna(subset=["人気", "単勝オッズ"])
                if len(gp):
                    fav_odds = float(gp.loc[gp["人気"].idxmin(), "単勝オッズ"])
            raw_agree = True
            if "AREru指数_raw" in g.columns and "人気" in g.columns:
                gr = g.dropna(subset=["AREru指数_raw", "人気"])
                if len(gr) >= 5:
                    raw_top = str(gr.loc[gr["AREru指数_raw"].idxmax(), "馬名"])
                    fav_name = str(gr.loc[gr["人気"].idxmin(), "馬名"])
                    raw_agree = raw_top == fav_name
            score_box[str(rid)] = {
                "gap": gap,
                "names": [str(x) for x in g2.head(3)["馬名"].tolist()],
                "fav_odds": fav_odds,
                "raw_agree": raw_agree,
            }

    box3=[]; box_strategy=[]; box_note=[]; box_gap=[]; box_fav=[]
    for _,row in result.iterrows():
        info = score_box.get(str(row["race_id"]), {})
        names = list(info.get("names") or [])
        gap = float(info.get("gap") or 0.0)
        fav_odds = info.get("fav_odds")
        try:
            fav_odds_f = float(fav_odds) if fav_odds is not None else float("nan")
        except (TypeError, ValueError):
            fav_odds_f = float("nan")
        raw_agree = bool(info.get("raw_agree", True))
        sa_gap = row["勝負ランク"] in ("S", "A") and gap >= BOX_WIDE_GAP_MIN
        while len(names) < 3:
            names.append("")
        trio = " － ".join(n for n in names[:3] if n)
        box3.append(trio)
        box_gap.append(round(gap, 2))
        box_fav.append(None if fav_odds_f != fav_odds_f else round(fav_odds_f, 2))
        wide_ok = (
            sa_gap
            and fav_odds_f == fav_odds_f
            and fav_odds_f < BOX_FAV_ODDS_MAX
            and raw_agree
            and trio.count("－") >= 1
        )
        if wide_ok:
            box_strategy.append("ワイドBOX3")
            box_note.append(
                f"S/A×GAP{gap:.1f}≥{BOX_WIDE_GAP_MIN:.0f}×1人気{fav_odds_f:.1f}<{BOX_FAV_ODDS_MAX}"
                f"×raw一致。boot5%≥100%の本線（n≈50/回収~130%）。"
            )
        else:
            box_strategy.append("見送り")
            if trio.count("－") < 1:
                box_note.append("BOX条件不足")
            elif sa_gap and not (fav_odds_f == fav_odds_f and fav_odds_f < BOX_FAV_ODDS_MAX):
                fav_txt = f"{fav_odds_f:.1f}" if fav_odds_f == fav_odds_f else "?"
                box_note.append(
                    f"1人気オッズ{fav_txt}≥{BOX_FAV_ODDS_MAX}のためワイド見送り"
                )
            elif sa_gap and not raw_agree:
                box_note.append("raw指数と1人気が不一致のためワイド見送り")
            elif row["勝負ランク"] in ("S", "A") and gap < BOX_WIDE_GAP_MIN:
                box_note.append(f"指数GAP{gap:.1f}<{BOX_WIDE_GAP_MIN:.0f}のため見送り")
            else:
                box_note.append("BOX条件不足（馬連BOXはboot希釈のため非推奨）")
    result["BOX3頭"] = box3
    result["BOX戦略"] = box_strategy
    result["BOX理由"] = box_note
    result["BOX指数GAP"] = box_gap
    result["BOX1人気オッズ"] = box_fav
    # ワイドBOX3 推奨レースは券種もワイドへ
    wide_box = result["BOX戦略"].eq("ワイドBOX3")
    if wide_box.any():
        result.loc[wide_box, "推奨券種"] = "ワイド"
        result.loc[wide_box, "馬券戦略理由"] = (
            result.loc[wide_box, "馬券戦略理由"].astype(str)
            + " / TrackB: fav<2.8×rawワイドBOX3"
        )
    return result,sd


# NAR Track B（暫定）: ワイドBOX4 × A/B × GAP>=6 × 1人気オッズ>=2.8
#   → 着順矯正後 ~150R / 回収~120% / boot p05~81（JRA本線の boot≥100 には未達）
NAR_BOX_WIDE_GAP_MIN = 6.0
NAR_BOX_FAV_ODDS_MIN = 2.8
NAR_BOX_TOP_N = 4
NAR_BOX_RANKS = ("A", "B")


def apply_nar_track_b_box(result: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """地方向け暫定 Track B。指数上位4頭のワイドBOX。"""
    out = result.copy()
    score_box: dict[str, dict] = {}
    if scores is not None and not scores.empty and {"race_id", "AREru指数", "馬名"}.issubset(scores.columns):
        sd = scores.copy()
        sd["race_id"] = sd["race_id"].astype(str)
        sd["AREru指数"] = pd.to_numeric(sd["AREru指数"], errors="coerce")
        if "人気" in sd.columns:
            sd["人気"] = pd.to_numeric(sd["人気"], errors="coerce")
        if "単勝オッズ" in sd.columns:
            sd["単勝オッズ"] = pd.to_numeric(sd["単勝オッズ"], errors="coerce")
        for rid, g in sd.groupby("race_id"):
            g2 = g.dropna(subset=["AREru指数"]).sort_values("AREru指数", ascending=False)
            if len(g2) < NAR_BOX_TOP_N:
                continue
            gap = float(g2.iloc[0]["AREru指数"] - g2.iloc[1]["AREru指数"])
            fav_odds = float("nan")
            if "人気" in g.columns and "単勝オッズ" in g.columns:
                gp = g.dropna(subset=["人気", "単勝オッズ"])
                if len(gp):
                    fav_odds = float(gp.loc[gp["人気"].idxmin(), "単勝オッズ"])
            score_box[str(rid)] = {
                "gap": gap,
                "names": [str(x) for x in g2.head(NAR_BOX_TOP_N)["馬名"].tolist()],
                "fav_odds": fav_odds,
            }

    box_heads: list[str] = []
    box_strategy: list[str] = []
    box_note: list[str] = []
    box_gap: list[float] = []
    box_fav: list[float | None] = []
    for _, row in out.iterrows():
        info = score_box.get(str(row["race_id"]), {})
        names = list(info.get("names") or [])
        gap = float(info.get("gap") or 0.0)
        try:
            fav_odds_f = float(info["fav_odds"]) if info.get("fav_odds") is not None else float("nan")
        except (TypeError, ValueError):
            fav_odds_f = float("nan")
        while len(names) < NAR_BOX_TOP_N:
            names.append("")
        heads = " － ".join(n for n in names[:NAR_BOX_TOP_N] if n)
        box_heads.append(heads)
        box_gap.append(round(gap, 2))
        box_fav.append(None if fav_odds_f != fav_odds_f else round(fav_odds_f, 2))
        rank = str(row.get("勝負ランク", ""))
        ab_gap = rank in NAR_BOX_RANKS and gap >= NAR_BOX_WIDE_GAP_MIN
        wide_ok = (
            ab_gap
            and fav_odds_f == fav_odds_f
            and fav_odds_f >= NAR_BOX_FAV_ODDS_MIN
            and heads.count("－") >= 1
        )
        if wide_ok:
            box_strategy.append("ワイドBOX4")
            box_note.append(
                f"暫定NAR: A/B×GAP{gap:.1f}≥{NAR_BOX_WIDE_GAP_MIN:.0f}"
                f"×1人気{fav_odds_f:.1f}≥{NAR_BOX_FAV_ODDS_MIN}"
                f"。boot p05≈81（JRA本線未達）。"
            )
        else:
            box_strategy.append("見送り")
            if heads.count("－") < 1:
                box_note.append("BOX条件不足")
            elif ab_gap and not (fav_odds_f == fav_odds_f and fav_odds_f >= NAR_BOX_FAV_ODDS_MIN):
                fav_txt = f"{fav_odds_f:.1f}" if fav_odds_f == fav_odds_f else "?"
                box_note.append(
                    f"1人気オッズ{fav_txt}<{NAR_BOX_FAV_ODDS_MIN}のためワイド見送り"
                )
            elif rank in NAR_BOX_RANKS and gap < NAR_BOX_WIDE_GAP_MIN:
                box_note.append(f"指数GAP{gap:.1f}<{NAR_BOX_WIDE_GAP_MIN:.0f}のため見送り")
            else:
                box_note.append("BOX条件不足（NAR暫定はワイドBOX4のみ）")

    out["BOX4頭"] = box_heads
    out["BOX3頭"] = box_heads  # UI互換: 4頭でも同カラムに載せる
    out["BOX戦略"] = box_strategy
    out["BOX理由"] = box_note
    out["BOX指数GAP"] = box_gap
    out["BOX1人気オッズ"] = box_fav
    wide_box = out["BOX戦略"].eq("ワイドBOX4")
    if wide_box.any():
        out.loc[wide_box, "推奨券種"] = "ワイド"
        reason = out.loc[wide_box, "馬券戦略理由"]
        if reason.isna().all() or "馬券戦略理由" not in out.columns:
            out.loc[wide_box, "馬券戦略理由"] = "TrackB NAR暫定: ワイドBOX4"
        else:
            out.loc[wide_box, "馬券戦略理由"] = (
                reason.astype(str) + " / TrackB NAR暫定: A/B×gap×fav≥2.8ワイドBOX4"
            )
    return out

