"""Daily rolling pair formation. No forward prices are supplied to form()."""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import polars as pl
from scipy.special import ndtr
from scipy.spatial.distance import pdist
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa import adfvalues
from statsmodels.tsa.stattools import adfuller, coint

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'Data/alpaca-pairs-funnel'
OUT = ROOT/'results/rolling'
MONTHS = (6,12,18,24)
ANCHOR = pd.Timestamp('2019-12-21')
SIZE, K, LAG = 200, 20, 5


def read_data():
    labels = pd.read_csv(ROOT/'Data/industry/historical_labels.csv',parse_dates=['published'])
    cal = pd.DatetimeIndex(pd.read_csv(DATA/'universe/calendar.csv',parse_dates=['date']).date)
    # This union only reduces disk I/O. At each cutoff use exactly one past snapshot.
    bars = (pl.scan_parquet(DATA/'stage1_daily/*.parquet').select('symbol','date','c','v')
            .filter(pl.col('symbol').is_in(labels.symbol.unique().tolist())).collect())
    def matrix(value):
        wide = bars.pivot(on='symbol',index='date',values=value).sort('date')
        return pd.DataFrame(wide.drop('date').to_numpy(), index=pd.to_datetime(wide['date'].to_numpy()),
                            columns=wide.drop('date').columns).reindex(cal)
    price, volume = matrix('c'), matrix('v')
    price = price.where((price>0) & (volume>0) & np.isfinite(price))
    return price, price*volume, labels


def offset(d, n):
    return d + pd.DateOffset(months=n)


def windows():
    for n in range(6,82,3):
        yield offset(ANCHOR,n), [m for m in MONTHS if m<=n]


def pool(past, turnover, labels, cutoff, longest):
    """Shared stocks across eligible lengths; selection based on past turnover only."""
    assert past.index.max() <= cutoff and turnover.index.max() <= cutoff
    available = labels.loc[labels.published < past.index.max()]
    meta = available[available.published==available.published.max()].set_index('symbol')
    sample = past.loc[past.index > offset(cutoff,-longest)]
    complete = sample.columns[sample.notna().all()]
    ids = sorted(set(complete) & set(meta.index))
    liquidity = turnover.loc[turnover.index>offset(cutoff,-6),ids].median()
    order = liquidity.sort_values(ascending=False,kind='stable').head(SIZE)
    assert len(order)==SIZE
    result = meta.loc[order.index].copy()
    result['median_usd'] = order
    result['liq_rank'] = np.arange(1,SIZE+1)
    result['eligible'] = len(ids)
    result['cutoff'] = cutoff
    return result.sort_index().rename_axis('symbol')


def residual_adf(e):
    """Batched residual ADF, no trend. Fit six nested lag orders on common dates
    for BIC, then refit chosen lag on all its available dates, as in statsmodels.
    """
    delta = np.diff(e,axis=1)
    def gram(lag):
        # columns: lagged level, differences at lags 1..lag, dependent difference
        n = delta.shape[1]-lag
        cols = [e[:,lag:-1]] + [delta[:,lag-j:-j] for j in range(1,lag+1)] + [delta[:,lag:]]
        block = np.stack(cols,axis=2)
        return block.transpose(0,2,1) @ block,n
    g, n = gram(LAG)
    costs = []
    for k in range(1,LAG+2):
        rhs = g[:,:k,-1:]
        coef = np.linalg.solve(g[:,:k,:k],rhs)
        rss = g[:,-1,-1] - (rhs*coef).sum(axis=(1,2))
        costs.append(n*np.log(rss/n)+k*np.log(n))
    lag = np.argmin(costs,axis=0)
    stat = np.empty(len(e))
    for j in np.unique(lag):
        use = lag==j
        v,obs = gram(j)
        v = v[use]
        inv = np.linalg.inv(v[:,:-1,:-1])
        rhs = v[:,:-1,-1:]
        coef = inv @ rhs
        rss = v[:,-1,-1] - (rhs*coef).sum(axis=(1,2))
        stat[use] = coef[:,0,0]/np.sqrt(inv[:,0,0]*rss/(obs-j-1))
    return stat, lag


def eg_pvalue(stat):
    """MacKinnon N=2, trend='c', same coefficients as statsmodels.coint."""
    def coefficient(table):
        return table['c'][1]
    left = np.polyval(coefficient(adfvalues._tau_smallps)[::-1],stat)
    right = np.polyval(coefficient(adfvalues._tau_largeps)[::-1],stat)
    p = ndtr(np.where(stat<=coefficient(adfvalues._tau_stars),left,right))
    p[stat>coefficient(adfvalues._tau_maxs)] = 1
    p[stat<coefficient(adfvalues._tau_mins)] = 0
    return p


def form(train, members):
    assert train.columns.equals(members.index) and train.notna().all().all()
    names = train.columns.to_numpy()
    prices = train.to_numpy().T
    logs = np.log(prices)
    i,j = np.triu_indices(len(names),1)
    sector = members.industry.to_numpy()
    same = sector[i]==sector[j]
    ssd = pdist(prices/prices[:,0,None],metric='sqeuclidean')
    means = logs.mean(axis=1)
    cov = np.cov(logs)
    beta = cov[i,j]/cov[j,j]
    alpha = means[i]-beta*means[j]
    assert (cov[i,i]-beta*cov[i,j] > 1e-8).all()
    chunks = []
    for start in range(0,len(i),1024):
        h = slice(start,start+1024)
        residual = logs[i[h]]-alpha[h,None]-beta[h,None]*logs[j[h]]
        chunks.append(residual_adf(residual))
    stat, lag = [np.concatenate(parts) for parts in zip(*chunks)]
    raw = eg_pvalue(stat)
    assert np.isfinite(stat).all() and np.isfinite(raw).all() and same.sum()>=K
    # Independent implementation check on leaders, varied lags and a fixed random sample.
    checks = np.unique(np.r_[stat.argmin(),ssd.argmin(),np.flatnonzero(same)[stat[same].argmin()],
                             np.unique(lag,return_index=True)[1],
                             np.random.default_rng(6980+len(train)).choice(len(i),6,replace=False)])
    for q in checks:
        ref = coint(logs[i[q]],logs[j[q]],trend='c',maxlag=LAG,autolag='bic')
        np.testing.assert_allclose([stat[q],raw[q]],ref[:2],rtol=1e-7,atol=1e-9)
    def adf(z):
        return adfuller(z,maxlag=LAG,regression='c',autolag='bic',result_object=False)[1]
    diag = pd.DataFrame({'level_p':[adf(z) for z in logs],
                         'diff_p':[adf(np.diff(z)) for z in logs]},index=members.index)
    ok = ((diag.level_p>=.05)&(diag.diff_p<.05)).to_numpy()
    pairs = pd.DataFrame(dict(y=names[i],x=names[j],same=same,ssd=ssd,eg=stat,lag=lag,
                              p=raw,alpha=alpha,beta=beta,i1=ok[i]&ok[j]))
    for name,eligible in [('all',np.ones(len(i),bool)),('industry',same)]:
        pairs.loc[eligible,'holm_'+name] = multipletests(raw[eligible],method='holm')[1]
    return pairs, diag, len(checks)


def main():
    t = time.monotonic()
    (OUT/'ranks').mkdir(parents=True,exist_ok=True)
    price,turnover,labels = read_data()
    price.to_csv(OUT/'prices.csv')
    stock_rows, diagnostics, schedule = [],[],[]
    for end, lengths in windows():
        past = price.loc[:end]
        universe = pool(past,turnover.loc[:end],labels,end,max(lengths))
        stock_rows.append(universe)
        for m in lengths:
            train = past.loc[past.index>offset(end,-m),universe.index]
            ranks, diag, checks = form(train,universe)
            key = f'{end.date()}_{m}'
            pl.DataFrame(ranks.to_dict('list')).write_parquet(OUT/'ranks'/f'{key}.parquet')
            diagnostics.append(diag.assign(key=key))
            schedule.append(dict(key=key,cutoff=end,months=m,start=train.index[0],last=train.index[-1],
                                 n=len(train),test_end=offset(end,3),snapshot=universe.published.iloc[0],
                                 eligible=universe.eligible.iloc[0],industries=universe.industry.nunique(),
                                 same_pairs=ranks.same.sum(),checked=checks,common=len(lengths)==4))
        print(end.date(),len(schedule),'windows, seconds',round(time.monotonic()-t,1),flush=True)
    pd.concat(stock_rows).to_csv(OUT/'universe.csv')
    pd.concat(diagnostics).to_csv(OUT/'adf.csv')
    pd.DataFrame(schedule).to_csv(OUT/'schedule.csv',index=False)


if __name__=='__main__':
    main()
