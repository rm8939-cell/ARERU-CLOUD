from flask import Flask,render_template,request
import subprocess,sys,json,re
from pathlib import Path
from datetime import date
import os
import pandas as pd
from areru_engine import parse_date

app=Flask(__name__)
BASE=Path(__file__).resolve().parent
DATA=BASE/'data'; ARCH=DATA/'predictions_by_date'; ARCH.mkdir(parents=True,exist_ok=True)
NAR_ARCH=DATA/'nar'/'predictions_by_date'; NAR_ARCH.mkdir(parents=True,exist_ok=True)
RUNNERS=DATA/'runners.csv'
LEGACY=DATA/'score_test_data.csv'

def _runner_path():
    if RUNNERS.exists(): return RUNNERS
    if LEGACY.exists(): return LEGACY
    return None

def _arch(source='jra'):
    return NAR_ARCH if source=='nar' else ARCH

def dates(source='jra'):
    """開催日一覧。JRAは runners.csv+predictions、NARは data/nar/predictions_by_date。"""
    found=set()
    if source=='nar':
        for f in NAR_ARCH.glob('predictions_*.csv'):
            m=re.fullmatch(r'predictions_(\d{4}-\d{2}-\d{2})\.csv', f.name)
            if m: found.add(m.group(1))
        return sorted(found, reverse=True)
    p=_runner_path()
    if p is not None:
        try:
            d=parse_date(pd.read_csv(p,usecols=['日付'])['日付']).dropna().dt.strftime('%Y-%m-%d')
            found.update(d.unique().tolist())
        except Exception:
            pass
    for f in ARCH.glob('predictions_*.csv'):
        m=re.fullmatch(r'predictions_(\d{4}-\d{2}-\d{2})\.csv', f.name)
        if m: found.add(m.group(1))
    return sorted(found, reverse=True)

def ensure(d):
    f=ARCH/f'predictions_{d}.csv'; regen=True
    if f.exists():
        try: regen='印データ' not in pd.read_csv(f,nrows=1).columns
        except: regen=True
    if regen:
        # runners が無い/対象日が無い場合は refresh で取得を試みる
        need_refresh=False
        rp=_runner_path()
        if rp is None:
            need_refresh=True
        else:
            try:
                rd=parse_date(pd.read_csv(rp,usecols=['日付'])['日付']).dt.strftime('%Y-%m-%d')
                need_refresh=d not in set(rd.dropna().tolist())
            except Exception:
                need_refresh=True
        if need_refresh:
            subprocess.run([sys.executable,'refresh_data.py','--dates',d,'--skip-predict'],check=True,timeout=900)
        subprocess.run([sys.executable,'replay_predict.py',d],check=True,timeout=240)
    return f

def prep(records):
    for r in records:
        try: r['印一覧']=json.loads(r.get('印データ','[]'))
        except: r['印一覧']=[]
        for k in ['ワイド買い目','馬連買い目','三連複買い目']:
            r[k+'一覧']=str(r.get(k,'見送り')).split('｜')
    return records

def clean_horse(x):
    return re.sub(r'\s+','',str(x)).strip()

def attach_results(records):
    rp=DATA/'results.csv'
    if not rp.exists(): return records, False
    try:
        rdf=pd.read_csv(rp).fillna('')
    except: return records, False
    lookup={(str(x['race_id']),clean_horse(x['馬名'])):str(x['着順']) for _,x in rdf.iterrows()}
    any_result=False
    for r in records:
        rid=str(r['race_id'])
        entries=[('◎',r.get('本命',''))]+[(x.get('印',''),x.get('馬名','')) for x in r.get('印一覧',[])]
        seen=set(); review=[]
        for mark,name in entries:
            key=(rid,clean_horse(name))
            if name and name not in seen:
                seen.add(name)
                finish=lookup.get(key,'')
                if finish: any_result=True
                review.append({'印':mark,'馬名':name,'着順':finish or '結果待ち'})
        r['結果一覧']=review
        main_finish=lookup.get((rid,clean_horse(r.get('本命',''))),'')
        if main_finish:
            r['AI振り返り']=f"◎{r.get('本命')}は{main_finish}着。軸評価を実着順と照合済み。印上位の着順を見て、次回の重み調整候補として蓄積します。"
        else:
            r['AI振り返り']='このレースの確定結果はまだ保存されていません。結果取得後に自動照合します。'
    return records, any_result


def analysis_data(records):
    if not records:
        return {'total':0,'verified':0,'ranks':[],'venues':[],'bands':[]}
    df=pd.DataFrame([{'rank':str(r.get('勝負ランク','')),'venue':str(r.get('開催地','')),
                      'score':float(r.get('BET期待値',0) or 0),
                      'verified':any(str(x.get('着順','')) not in ('','結果待ち') for x in r.get('結果一覧',[]))}
                     for r in records])
    rank_labels=['S','A','B','C','D'] if any(str(r.get('勝負ランク',''))=='D' for r in records) else ['S','A','B','C']
    ranks=[{'label':x,'count':int((df['rank']==x).sum())} for x in rank_labels]
    venues=[{'label':str(k),'count':int(v)} for k,v in df['venue'].value_counts().items()]
    bands=[]
    for label,lo,hi in [('～69',0,70),('70～79',70,80),('80～89',80,90),('90～',90,101)]:
        bands.append({'label':label,'count':int(((df['score']>=lo)&(df['score']<hi)).sum())})
    return {'total':len(df),'verified':int(df['verified'].sum()),'ranks':ranks,'venues':venues,'bands':bands}

@app.route('/')
def index():
    source=request.args.get('source','jra')
    mode=request.args.get('mode','predict')
    av=dates(source); selected=request.args.get('date','').strip() or (av[0] if av else '')
    races=[]; targets=[]; message='予想データがありません'; has_results=False

    if selected in av:
        try:
            if source=='nar':
                path=NAR_ARCH/f'predictions_{selected}.csv'
                if not path.exists():
                    raise FileNotFoundError(path)
                df=pd.read_csv(path).fillna('なし')
                # BOX列が無ければ scores から暫定ルールを付与（保存はしない）
                if 'BOX戦略' not in df.columns:
                    from areru_engine import apply_nar_track_b_box
                    sp=NAR_ARCH/f'scores_{selected}.csv'
                    scores=pd.read_csv(sp) if sp.exists() else pd.DataFrame()
                    df=apply_nar_track_b_box(df, scores).fillna('なし')
                races=prep(df.to_dict('records'))
                has_results=False
                targets=sorted(
                    [r for r in races if r.get('BOX戦略')=='ワイドBOX4' or r.get('勝負ランク') in ['A']],
                    key=lambda x: (0 if x.get('BOX戦略')=='ワイドBOX4' else 1, -float(x.get('BET期待値',0) or 0)),
                )[:5]
                message=f'{selected} / NAR Track B 暫定（ワイドBOX4）'
            else:
                df=pd.read_csv(ensure(selected)).fillna('なし')
                races=prep(df.to_dict('records'))
                races,has_results=attach_results(races)
                targets=sorted([r for r in races if r.get('勝負ランク') in ['S','A']],key=lambda x:float(x.get('BET期待値',0)),reverse=True)[:5]
                message=f'{selected} / ' + ('結果検証モード' if mode=='result' else 'AI仮想レース分析 β版')
        except Exception as e: message=f'生成エラー: {e}'
    elif selected: message=f'{selected} は保存データにありません'
    return render_template('index.html',races=races,targets=targets,selected_date=selected,today=date.today().isoformat(),
        message=message,available_dates=av,source=source,mode=mode,has_results=has_results,analysis=analysis_data(races))

@app.route('/refresh', methods=['POST','GET'])
def refresh_route():
    """最新開催日を取得して runners / predictions を更新。"""
    try:
        subprocess.run([sys.executable,'refresh_data.py','--latest-only'],check=True,timeout=1800)
        av=dates()
        return {'ok':True,'dates':av,'latest':av[0] if av else None}
    except Exception as e:
        return {'ok':False,'error':str(e)}, 500

@app.route('/health')
def health():
    av=dates()
    meta={}
    mp=DATA/'refresh_meta.json'
    if mp.exists():
        try: meta=json.loads(mp.read_text(encoding='utf-8'))
        except Exception: meta={}
    return {
        'ok':True,
        'available_dates':av,
        'latest':av[0] if av else None,
        'runners':str(RUNNERS if RUNNERS.exists() else LEGACY),
        'latest_refresh':meta,
    }

if __name__=='__main__':
    app.run(host='0.0.0.0',port=int(os.environ.get('PORT','5001')),debug=False)
