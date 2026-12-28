"""Six-month full-universe rankings. Keep formation files free of future outcomes."""
import numpy as np
import pandas as pd
import polars as pl
from statsmodels.stats.multitest import multipletests

if __package__:
    from . import rank, convergence as cv
else:
    import rank
    import convergence as cv

DEST = rank.ROOT/'results/pools'
SIZES = (20, 50, 100, 200)
SCORES = {'EG': 'eg', 'SSD': 'ssd'}
N = rank.SIZE*(rank.SIZE-1)//2


def archive(cutoff, train, members, pairs):
    """One row per unordered pair with two separate ranks. No post-cutoff prices."""
    assert len(pairs) == N and len(train.columns) == rank.SIZE
    assert train.index.max() <= cutoff and members.published.max() < train.index.max()
    assert (pairs.y < pairs.x).all() and not pairs.duplicated(['y','x']).any()
    names = members.company
    assert set(pairs.y) | set(pairs.x) == set(names.index)
    np.testing.assert_allclose(pairs.holm_all, multipletests(pairs.p, method='holm')[1])
    out = pairs.drop(columns='holm_industry').copy()
    out['confirmed'] = (out.holm_all <= .05) & out.i1
    out['company_y'] = out.y.map(names)
    out['company_x'] = out.x.map(names)
    out['cutoff'] = cutoff
    out['last_session'] = train.index[-1]
    out['first_session'] = train.index[0]
    out['snapshot'] = members.published.iloc[0]
    for score in SCORES.values():
        order = out.sort_values([score,'y','x']).index
        out.loc[order, score+'_rank'] = np.arange(1,N+1)
        out[score+'_rank'] = out[score+'_rank'].astype('int32')
    cols = 'cutoff eg_rank ssd_rank y company_y x company_x eg ssd p holm_all i1 confirmed alpha beta lag same first_session last_session snapshot'
    return out[cols.split()].sort_values('eg_rank').reset_index(drop=True)


def shortlist(table, train):
    """Flat list per method, including the spread parameters needed for later work."""
    lists = []
    logs = np.log(train)
    for method,score in SCORES.items():
        top = table.nsmallest(max(SIZES), score+'_rank').copy()
        top.insert(1, 'method', method)
        top.insert(2, 'rank', top[score+'_rank'])
        errors = (logs[top.y].to_numpy() - top.alpha.to_numpy()
                  - logs[top.x].to_numpy()*top.beta.to_numpy())
        top['train_mean'] = errors.mean(axis=0)
        top['train_sd'] = errors.std(axis=0, ddof=1)
        assert top.train_sd.gt(0).all()
        lists.append(top)
    return pd.concat(lists, ignore_index=True)


def research_pool(top):
    """Use constant rank cutoffs on all dates. Overlapping pairs appear only once."""
    unique = top.drop_duplicates(['cutoff','y','x']).drop(columns=['method','rank']).copy()
    unique['in_eg200'] = unique.eg_rank <= 200
    unique['in_ssd100'] = unique.ssd_rank <= 100
    return unique[unique.in_eg200 | unique.in_ssd100]


def build():
    price, turnover, labels = rank.read_data()
    schedule = pd.read_csv(rank.OUT/'schedule.csv', parse_dates=['cutoff','start','last','snapshot'])
    universe = pd.read_csv(rank.OUT/'universe.csv', parse_dates=['cutoff','published'])
    historical = schedule[schedule.months == 6].set_index('cutoff')
    latest = rank.offset(historical.index.max(), 3)
    assert price.index[-1] == latest
    records, lists, counts, confirmed = [], [], [], []
    for end in [*historical.index, latest]:
        past = price.loc[:end]
        months = (end.year-rank.ANCHOR.year)*12 + end.month-rank.ANCHOR.month
        members = rank.pool(past, turnover.loc[:end], labels, end,
                            max(m for m in rank.MONTHS if m <= months))
        train = past.loc[past.index > rank.offset(end,-6), members.index]
        assert train.notna().all().all()
        if end == latest:
            pairs, _, _ = rank.form(train, members)
        else:
            w = historical.loc[end]
            saved = universe[universe.cutoff == end].set_index('symbol')
            pd.testing.assert_frame_equal(members, saved[members.columns], check_dtype=False)
            assert (w.start,w.last,w.n,w.snapshot) == (train.index[0],train.index[-1],
                                                      len(train),members.published.iloc[0])
            pairs = pd.DataFrame(pl.read_parquet(rank.OUT/'ranks'/f'{w.key}.parquet').to_dict(as_series=False))
        full = archive(end,train,members,pairs)
        top = shortlist(full,train)
        confirmed.append(full[full.confirmed])
        count = dict(cutoff=end, snapshot=full.snapshot.iloc[0], eligible=members.eligible.iloc[0],
                     stocks=len(members), pairs=len(full), raw_p05=(full.p<.05).sum(),
                     holm=(full.holm_all<=.05).sum(), confirmed=full.confirmed.sum())
        for k in SIZES:
            count[f'overlap_{k}'] = ((full.eg_rank<=k) & (full.ssd_rank<=k)).sum()
            count[f'union_{k}'] = 2*k-count[f'overlap_{k}']
            count[f'eg_confirmed_{k}'] = ((full.eg_rank<=k) & full.confirmed).sum()
        pool = research_pool(top)
        for name,sub in [('eg200',pool[pool.in_eg200]),('ssd100',pool[pool.in_ssd100])]:
            freq = pd.concat([sub.y, sub.x]).value_counts().sort_index()
            count[name+'_most_used'] = freq.idxmax()
            count[name+'_uses'] = freq.max()
        count['pool_size'] = len(pool)
        count['pool_overlap'] = int((pool.in_eg200 & pool.in_ssd100).sum())
        counts.append(count)
        if end == latest:
            full.to_csv(DEST/'latest_ranking.csv',index=False)
            pool.to_csv(DEST/'latest_candidates.csv',index=False)
        else:
            records.append(pl.DataFrame(full.to_dict('list')))
            lists.append(top)
    pl.concat(records).write_parquet(DEST/'history_ranking.parquet', row_group_size=N)
    history = pd.concat(lists,ignore_index=True)
    research_pool(history).to_csv(DEST/'history_candidates.csv',index=False)
    pd.concat(confirmed).to_csv(DEST/'confirmed.csv',index=False)
    pd.DataFrame(counts).to_csv(DEST/'counts.csv', index=False)
    print('Latest',counts[-1],flush=True)
    return history


def evaluate(top):
    # Only use the already frozen historical top 200 per method for validation.
    prices = np.log(pd.read_csv(rank.OUT/'prices.csv',index_col=0,parse_dates=True))
    rows = []
    for end, group in top.groupby('cutoff'):
        for h in cv.H:
            right = rank.offset(end,h)
            if right > prices.index[-1]:
                continue
            test = prices.loc[(prices.index>end)&(prices.index<=right)]
            assert test.index[0] > end
            cache = {}
            for r in group.itertuples():
                pair = (r.y,r.x)
                if pair not in cache:
                    z = (test[r.y].values-r.alpha-r.beta*test[r.x].values-r.train_mean)/r.train_sd
                    cache[pair] = cv.evaluate(z,test.index)
                rows.append(dict(cutoff=end,method=r.method,rank=r.rank,y=r.y,x=r.x,
                                 horizon=h,first=test.index[0],last=test.index[-1],sessions=len(test),
                                 **cache[pair]))
    d = pd.DataFrame(rows)
    d.to_csv(DEST/'outcomes.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    return d


def holm_adjust(p):
    """Holm step-down, retaining original row order for many small validation lists."""
    values = p.to_numpy()
    order = np.argsort(values)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order]*np.arange(len(p),0,-1)))
    return adjusted


def aggregate(d):
    keys = ['horizon','method','size']
    # Recompute the auxiliary Holm correction inside each list, never across pooled quarters.
    groups = []
    prev = 0
    for k in SIZES:
        for selection,lo in [('top',0),('band',prev)]:
            a = d[(d['rank']>lo)&(d['rank']<=k)].copy()
            ok = a.status.ne('missing')
            a.loc[ok,'adf_holm'] = a[ok].groupby(['cutoff','horizon','method']).adf_p.transform(holm_adjust)
            groups.append(a.assign(size=k,selection=selection,rank_from=lo+1))
        prev = k
    expanded = pd.concat(groups,ignore_index=True)
    top = expanded[expanded.selection=='top']
    summary = cv.totals(top, keys)
    summary.to_csv(DEST/'quality.csv',index=False)
    bands = expanded[expanded.selection=='band']
    cv.totals(bands,keys+['rank_from']).to_csv(DEST/'marginal.csv',index=False)
    quarter = cv.totals(top,keys+['cutoff'])
    quarter.to_csv(DEST/'quarterly.csv',index=False)
    common = top[top.cutoff.between('2021-12-21','2026-06-21')]
    cv.totals(common,keys).to_csv(DEST/'common19.csv',index=False)
    # Evaluate the exact union once per pair and period, separately from the two methods.
    pool = d[(d.method=='EG') | (d['rank']<=100)].drop_duplicates(['cutoff','horizon','y','x']).copy()
    ok = pool.status.ne('missing')
    pool.loc[ok,'adf_holm'] = pool[ok].groupby(['cutoff','horizon']).adf_p.transform(holm_adjust)
    cv.totals(pool,['horizon']).to_csv(DEST/'combined.csv',index=False)
    compare(quarter)
    print(summary.query('horizon==3').to_string(index=False))


def compare(quarter):
    """Paired differences, resampling four-quarter blocks with the same indices for both sizes."""
    rng = np.random.default_rng(6980)
    rows = []
    for h,tab in quarter.groupby('horizon'):
        n = tab.cutoff.nunique()
        starts = rng.integers(0,n,(10000,(n+3)//4,1))
        ix = ((starts+np.arange(4))%n).reshape(10000,-1)[:,:n]
        for method,g in tab.groupby('method'):
            data = {k:t.sort_values('cutoff') for k,t in g.groupby('size')}
            for k,base in [(50,20),(100,20),(200,20),(100,50),(200,100)]:
                for metric,num,den in [('ncr','unresolved','triggered'),('avg_days','duration_sum','completed'),
                                       ('cross60','cross60','valid'),('adf_rate','adf_pass','valid')]:
                    def pooled(size,sel):
                        t = data[size]
                        a,b = t[num].to_numpy(),t[den].to_numpy()
                        if metric=='cross60':
                            a = a*b
                        return a[sel].sum(axis=-1)/b[sel].sum(axis=-1)
                    diff = pooled(k,ix)-pooled(base,ix)
                    lo,hi = np.quantile(diff,[.025,.975])
                    delta = pooled(k,slice(None))-pooled(base,slice(None))
                    rows.append([h,method,k,base,metric,delta,lo,hi])
    pd.DataFrame(rows,columns=['horizon','method','size','base','metric','difference','low','high']).to_csv(
        DEST/'contrasts.csv',index=False)


if __name__ == '__main__':
    DEST.mkdir(parents=True,exist_ok=True)
    history = build()
    aggregate(evaluate(history))
