"""Audit saved lists, rank boundaries, outcomes and the earlier Top 20 benchmark."""
import json
import numpy as np
import pandas as pd
import polars as pl
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.stats.multitest import multipletests

if __package__:
    from .pool_size import DEST, SIZES, N, rank, cv, holm_adjust
else:
    from pool_size import DEST, SIZES, N, rank, cv, holm_adjust


def check(*, published_only=False):
    def read(name):
        return pd.read_csv(DEST/name)
    counts = read('counts.csv')
    history, latest = read('history_candidates.csv'), read('latest_candidates.csv')
    candidates = pd.concat([history,latest], ignore_index=True)
    confirmed = read('confirmed.csv')
    oos = read('outcomes.csv.gz')
    if published_only:
        last = counts.cutoff.max()
    else:
        prices = pd.read_csv(rank.OUT/'prices.csv', index_col=0)
        last = prices.index[-1]
    assert latest.cutoff.unique().tolist() == [last] and history.cutoff.max() < last
    assert (oos['first'] > oos.cutoff).all() and oos.cutoff.max() < last
    assert len(oos) == (26+26+25)*400
    assert not candidates.duplicated(['cutoff','y','x']).any()
    assert not (set(candidates.columns) & {'status','first_trigger','first_return','adf_pass','horizon'})
    assert len(counts)==27 and counts.pool_size.sum()==len(candidates)
    assert counts.confirmed.sum()==len(confirmed)
    if not published_only:
        archive = pl.scan_parquet(DEST/'history_ranking.parquet')
        assert archive.select(pl.len()).collect().item()==26*N
    n = 0
    for w in counts.itertuples():
        if published_only and w.cutoff != last:
            a = history[history.cutoff == w.cutoff]
            assert len(a) == w.pool_size == 300 - w.pool_overlap
            assert a.in_eg200.sum() == 200 and a.in_ssd100.sum() == 100
            assert (a.in_eg200 | a.in_ssd100).all()
            assert confirmed.cutoff.eq(w.cutoff).sum() == w.confirmed
            continue
        if w.cutoff==last:
            d = read('latest_ranking.csv')
        else:
            raw = archive.filter(pl.col('cutoff').dt.strftime('%Y-%m-%d')==w.cutoff).collect()
            d = pd.DataFrame(raw.to_dict(as_series=False))
            for key in ['snapshot','cutoff','first_session','last_session']:
                d[key] = pd.to_datetime(d[key]).dt.strftime('%Y-%m-%d')
        assert len(d)==N and d.cutoff.eq(w.cutoff).all()
        assert (d.snapshot < d.last_session).all() and (d.last_session<=w.cutoff).all()
        assert len(set(d.y)|set(d.x))==200 and (d.y<d.x).all() and not d.duplicated(['y','x']).any()
        def pairs(t):
            return set(zip(t.y,t.x))
        a = candidates[candidates.cutoff==w.cutoff]
        assert len(a)==w.pool_size==300-w.pool_overlap
        assert pairs(a[a.in_eg200])==pairs(d[d.eg_rank<=200])
        assert pairs(a[a.in_ssd100])==pairs(d[d.ssd_rank<=100])
        assert pairs(confirmed[confirmed.cutoff==w.cutoff])==pairs(d[d.i1 & (d.holm_all<=.05)])
        assert (d.confirmed==(d.i1 & (d.holm_all<=.05))).all()
        if not published_only:
            train = prices.loc[d.first_session.iloc[0]:d.last_session.iloc[0]]
        for score in ['eg','ssd']:
            ordered = d.sort_values([score,'y','x'])
            np.testing.assert_array_equal(ordered[score+'_rank'],np.arange(1,N+1))
            if w.cutoff!=last:
                tests = oos[(oos.cutoff==w.cutoff)&(oos.method==score.upper())]
                for h,g in tests.groupby('horizon'):
                    assert list(zip(g.y,g.x)) == list(zip(ordered.y[:200],ordered.x[:200]))
                    assert list(g['rank'])==list(range(1,201))
            if published_only:
                continue
            # Independent spot checks using the source prices at every selection boundary.
            for k in [1,*SIZES]:
                r = ordered.iloc[k-1]
                y,x = train[[r.y,r.x]].values.T
                np.testing.assert_allclose(np.sum((y/y[0]-x/x[0])**2),r.ssd,rtol=1e-8)
                ref = coint(np.log(y),np.log(x),trend='c',maxlag=5,autolag='bic')
                np.testing.assert_allclose(ref[:2],[r.eg,r.p],rtol=1e-7,atol=1e-9)
                n += 1
                if w.cutoff==last:
                    def i1(v):
                        def p(z):
                            return adfuller(z, maxlag=5, autolag='bic', result_object=False)[1]
                        return p(np.log(v))>=.05 and p(np.diff(np.log(v)))<.05
                    assert (i1(y) and i1(x)) == r.i1
    pool = oos.merge(history[['cutoff','y','x']],on=['cutoff','y','x'],validate='many_to_one')
    pool = pool.drop_duplicates(['cutoff','horizon','y','x'])
    for row in read('combined.csv').itertuples():
        subset = pool[pool.horizon==row.horizon]
        assert row.selected==len(subset)
        assert row.returned==subset.status.eq('returned').sum()
        assert row.unresolved==subset.status.eq('unresolved').sum()
    previous = pd.read_csv(cv.OUT/'pairs.csv.gz')
    old = previous[(previous.months==6)&(previous.scope=='all')&(previous['sample']=='rank')]
    keys = ['cutoff','method','horizon','rank']
    cols = ['y','x','status','completed','duration_sum','censored','cross60','adf_stat','adf_pass']
    def index(t):
        return t.set_index(keys).sort_index()[cols]
    pd.testing.assert_frame_equal(index(oos[oos['rank']<=20]),index(old),rtol=1e-7,atol=1e-9)
    for w in read('quality.csv').itertuples():
        t = oos[(oos.method==w.method)&(oos.horizon==w.horizon)&(oos['rank']<=w.size)]
        assert len(t)==w.selected==w.size*w.origins
        assert w.missing+w.no_trigger+w.returned+w.unresolved==w.selected
        valid = t[t.status!='missing']
        np.testing.assert_allclose([w.ncr,w.avg_days,w.cross60,w.adf_rate],
             [(t.status=='unresolved').sum()/t.first_trigger.count(),
              t.duration_sum.sum()/t.completed.sum(),(60*valid.crossings/valid.sessions).mean(),
              (valid.adf_stat<valid.adf_cv5).mean()])
        p = valid.groupby('cutoff').get_group(valid.cutoff.iloc[0]).adf_p
        np.testing.assert_allclose(holm_adjust(p),multipletests(p,method='holm')[1])
    if published_only:
        print(f"Verified {len(history)} historical and {len(latest)} latest candidates, "
              f"{len(oos)} outcomes and 24 summary groups")
        return
    audit = dict(verified=True,ranking_rows=len(counts)*N,boundaries_checked=n,
                 historical_pool_rows=len(history),latest_pool_rows=len(latest),
                 outcomes=len(oos),top20_reconciled=len(old),summary_groups=24)
    (DEST/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(audit)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--published-only', action='store_true',
                        help='Check published tables without local prices or historical rankings')
    check(**vars(parser.parse_args()))
