"""Daily $5m screen and exact batched EG/SSD scores. Run from project root."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import time
import numpy as np
import pandas as pd
import polars as pl
from scipy.spatial.distance import pdist
from statsmodels.tsa import adfvalues
from statsmodels.tsa.stattools import coint, adfuller
from rolling import rank

ROOT = rank.ROOT
OUT = ROOT/'results/turnover5m'
SCREEN = ROOT/'results/broad'
CACHE = OUT/'scores'
TMP = ROOT/'tmp'


def price_panel():
    members = pd.read_csv(SCREEN/'windows.csv.gz',keep_default_na=False,parse_dates=['cutoff'])
    members = members[members.median_usd >= 5_000_000]
    names = sorted(members.symbol.unique())
    dates = pd.DatetimeIndex(pd.read_csv(rank.DATA/'universe/calendar.csv',parse_dates=['date']).date)
    a = np.full((len(dates),len(names)), np.nan)
    symbols = pd.Index(names)
    for f in sorted((rank.DATA/'stage1_daily').glob('*.parquet')):
        d = pl.read_parquet(f,columns=['date','symbol','c','v']).filter(
            pl.col('symbol').is_in(names),pl.col('c')>0,pl.col('v')>0)
        i = dates.get_indexer(pd.to_datetime(d['date'].to_numpy()))
        j = symbols.get_indexer(d['symbol'].to_numpy())
        assert min(i.min(initial=0),j.min(initial=0))>=0
        a[i,j] = d['c'].to_numpy()
    return pd.DataFrame(a,index=dates,columns=names),members


def compile_kernel():
    TMP.mkdir(exist_ok=True)
    target = TMP/'broad_adf.so'
    subprocess.run(['clang','-O3','-ffp-contract=fast','-fno-math-errno','-fassociative-math',
                    '-fno-signed-zeros','-fno-trapping-math','-fPIC','-shared',
                    '-fmodules-cache-path='+str(TMP/'modules'),str(ROOT/'rolling/broad_adf.c'),
                    '-o',str(target)],check=True,env=dict(os.environ,TMPDIR=str(TMP)))
    kernel = ct.CDLL(str(target))
    fp = np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    kernel.pairs.argtypes = [fp,ct.c_int,ct.c_int,ct.c_int,ct.c_int,fp,
                             np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')]
    kernel.diagnostics.argtypes = [fp,ct.c_int,ct.c_int,fp]
    kernel.diagnostics.restype = kernel.pairs.restype = None
    return kernel


def form(train, kernel, workers):
    p = np.ascontiguousarray(train.to_numpy().T)
    count,n = p.shape
    z = np.log(p)
    z -= z.mean(axis=1,keepdims=True)
    ssd = pdist(p/p[:,0,None],metric='sqeuclidean')
    stat = np.empty_like(ssd)
    lag = np.empty(len(ssd),dtype=np.uint8)
    diag = np.empty((count,2))
    kernel.diagnostics(z,n,count,diag)
    jobs = [workers.submit(kernel.pairs,z,n,i,min(i+16,count),count,stat,lag)
            for i in range(0,count,16)]
    for job in jobs:
        job.result()
    # All rows use the same lexicographic upper-triangle order as scipy.pdist.
    assert np.isfinite(diag).all() and np.array_equal(np.isnan(stat),lag==255)
    invalid = (lag==255)
    ssd[invalid] = np.nan
    idx = np.unique(np.r_[np.nanargmin(stat),np.nanargmin(ssd),np.unique(lag,return_index=True)[1],
                          np.random.default_rng(6980+n).choice(len(stat),7,replace=False)])
    starts = np.arange(count)*(2*count-1-np.arange(count))//2
    for pos in idx:
        i = starts.searchsorted(pos,side='right')-1
        j = i+1+pos-starts[i]
        if invalid[pos]:
            error = z[i] - z[j]*(z[i]@z[j])/(z[j]@z[j])
            assert error.var(ddof=1)<=1.001e-8 or error.var()/z[i].var()<=1.491e-6
            continue
        ref = coint(z[i],z[j],trend='c',maxlag=5,autolag='bic')
        np.testing.assert_allclose(stat[pos],ref[0],rtol=1e-6,atol=1e-7)
    for i in [0,count//2,count-1]:
        for k,v in enumerate([z[i],np.diff(z[i])]):
            ref = adfuller(v,regression='c',maxlag=5,autolag='bic',result_object=False)
            np.testing.assert_allclose(diag[i,k],ref[0],rtol=1e-6,atol=1e-7)
    ok = np.array([[adfvalues.mackinnonp(t,regression='c',N=1) for t in row] for row in diag])
    return ssd,stat,lag,ok,len(idx)


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    prices, members = price_panel()
    np.savez(OUT/'panel.npz',dates=prices.index.to_numpy(),names=np.asarray(prices.columns,dtype=str),
             values=prices.to_numpy())
    kernel = compile_kernel()
    t = time.monotonic()
    with ThreadPoolExecutor(max_workers=7) as pool:
        for end,group in reversed(list(members.groupby('cutoff'))):
            lengths = [m for m in rank.MONTHS if rank.offset(end,-m)>=rank.ANCHOR]
            if end == prices.index[-1]:
                lengths = [6,12]
            past = prices.loc[:end,sorted(group.symbol)]
            longest = past.loc[past.index>rank.offset(end,-max(lengths))]
            common = longest.columns[longest.notna().all()]
            for m in lengths:
                key = f'{end.date()}_{m}'
                dest = CACHE/(key+'.npz')
                train = past.loc[past.index>rank.offset(end,-m)]
                # Keep the entire six-month screen. For length comparisons use the
                # common subset, also extracted from these six-month results.
                if m>6:
                    train = train[common]
                assert np.isfinite(train.values).all()
                ssd,eg,lag,diag,checks = form(train,kernel,pool)
                temp = dest.with_suffix('.part.npz')
                np.savez(temp,screened=True,names=np.asarray(train.columns,dtype=str),ssd=ssd,eg=eg,
                         lag=lag,diag=diag,checks=checks,days=len(train))
                temp.replace(dest)
                print(key,len(train.columns),len(eg),round(time.monotonic()-t,1),flush=True)


if __name__=='__main__':
    main()
