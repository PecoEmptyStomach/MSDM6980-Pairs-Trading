"""Check point-in-time cuts, retained benchmarks, lists and report inputs."""
import json
import pandas as pd
import numpy as np
import polars as pl
from statsmodels.tsa.stattools import adfuller, coint
from rolling import rank
from rolling.broad_rank import CACHE, OUT, SCREEN
from rolling.broad_select import LATEST,panel


def compare_archive():
    tests, overlap, checks, excluded = 0,0,0,0
    for file in sorted(CACHE.glob('*.npz')):
        with np.load(file) as z:
            names = pd.Index(z['names'])
            n = len(names)
            old = rank.OUT/'ranks'/(file.stem+'.parquet')
            tests += len(z['lag'])
            excluded += int((z['lag']==255).sum())
            checks += int(z['checks'])
            if not old.exists():
                continue
            orig = pl.read_parquet(old)
            i = names.get_indexer(orig['y'].to_list())
            j = names.get_indexer(orig['x'].to_list())
            ok = (i>=0)&(j>=0)
            which = (i*(2*n-i-1)//2+j-i-1)[ok]
            usable = z['lag'][which]!=255
            for col in ('ssd','eg','lag'):
                v = z[col][which][usable]
                ref = orig[col].to_numpy()[ok][usable]
                np.testing.assert_allclose(v,ref,rtol=1e-6,atol=1e-7)
            overlap += len(v)
    assert overlap>1_000_000
    return dict(pair_windows=tests,excluded=excluded,reference_checks=checks,prior_scores_checked=overlap)


def verify():
    prices=panel()
    lists=pd.read_csv(OUT/'lists.csv.gz',keep_default_na=False,parse_dates=['cutoff'])
    schedule=pd.read_csv(OUT/'schedule.csv',parse_dates=['snapshot','cutoff','last'])
    assert len(schedule)==94 and (schedule.snapshot<schedule['last']).all()
    members=pd.read_csv(SCREEN/'windows.csv.gz',keep_default_na=False,parse_dates=['cutoff'])
    members=members[members.median_usd>=5_000_000]
    confirmed=0
    for end,g in members.groupby('cutoff'):
        src=pl.read_parquet(OUT/'ranks'/f'{end.date()}.parquet')
        assert set(src['y'].unique())|set(src['x'].unique()) == set(g.symbol)
        assert len(src)==len(g)*(len(g)-1)//2
        selected=lists[(lists.cutoff==end)&(lists.months==6)]
        for method in ['EG','SSD']:
            key=method.lower()+'_rank'
            top=src.filter(pl.col(key).is_between(1,200)).sort(key)
            names=selected[(selected.scope=='broad')&(selected.method==method)]
            assert list(zip(names.y,names.x))==top.select('y','x').rows()
            for k in [1,20,50,100,200]:
                r=names.iloc[k-1]
                train=prices.loc[(prices.index>rank.offset(end,-6))&(prices.index<=end),[r.y,r.x]]
                y,x=train.values.T
                ref=coint(y,x,trend='c',maxlag=5,autolag='bic')
                b,a=np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]),y,rcond=None)[0]
                np.testing.assert_allclose([ref[0],a,b,(y-b*x-a).std(ddof=1)],
                                           [r.eg,r.alpha,r.beta,r.train_sd],rtol=1e-6,atol=1e-7)
        formal=src.filter(pl.col('i1') & (pl.col('holm')<=.05))
        saved=selected[selected.scope=='formal']
        assert set(zip(saved.y,saved.x))==set(formal.select('y','x').rows())
        confirmed+=len(formal)
    outcomes=pd.read_csv(OUT/'outcomes.csv.gz',parse_dates=['cutoff','first','last'])
    assert (outcomes['first']>outcomes.cutoff).all() and outcomes.cutoff.max()<LATEST
    broad=outcomes[outcomes.scope=='broad']
    assert len(broad)==30800
    for row in pd.read_csv(OUT/'quality.csv').itertuples():
        sub=broad[(broad['rank']<=row.size)&(broad.method==row.method)&(broad.horizon==row.horizon)]
        assert row.selected==len(sub) and row.triggered==sub.first_trigger.count()
        np.testing.assert_allclose([row.ncr,row.avg_days,row.cross60,row.adf_rate],
                                   [sub.status.eq('unresolved').sum()/row.triggered,
                                    sub.duration_sum.sum()/sub.completed.sum(),
                                    (sub.crossings*60/sub.sessions).mean(),sub.adf_pass.mean()])
    for r in broad[broad['rank']==1].itertuples():
        train=prices.loc[(prices.index>rank.offset(r.cutoff,-6))&(prices.index<=r.cutoff),[r.y,r.x]]
        y,x=train.values.T
        b,a=np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]),y,rcond=None)[0]
        test=prices.loc[r.first:r.last,[r.y,r.x]]
        z=(test[r.y]-a-b*test[r.x]).values/(y-a-b*x).std(ddof=1)
        if np.isnan(z).any():
            assert r.status=='missing'
            continue
        adf=adfuller(z,maxlag=1,regression='c',autolag=None,result_object=False)
        np.testing.assert_allclose(adf[0],r.adf_stat,rtol=1e-6,atol=1e-7)
        hits=np.flatnonzero(abs(z)>2)
        status='no_trigger'
        if len(hits):
            status='returned' if (z[hits[0]+1:]*z[hits[0]]<=0).any() else 'unresolved'
        assert r.status==status
    return dict(cutoffs=27,formal_six_month=confirmed,validated_records=len(broad),verified=True)


if __name__=='__main__':
    result=compare_archive()
    result.update(verify())
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
