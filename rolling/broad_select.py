"""Build formation-only lists and complete six-month rankings from the numerical scores."""
import numpy as np
import pandas as pd
import polars as pl
from rolling import rank
from rolling.broad_rank import CACHE,OUT,SCREEN

LATEST = pd.Timestamp('2026-12-21')


def panel():
    with np.load(OUT/'panel.npz') as data:
        return pd.DataFrame(np.log(data['values']),index=pd.to_datetime(data['dates']),columns=data['names'])


def indices(n):
    i,j = np.triu_indices(n,1)
    return i.astype(np.int32),j.astype(np.int32)


def order_and_rank(score):
    order = np.argsort(score,kind='stable').astype(np.int32)
    pos = np.empty_like(order)
    pos[order] = np.arange(1,len(order)+1,dtype=np.int32)
    return order,pos


def holm(p):
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return out


def top(values,mask,k):
    eligible = np.flatnonzero(mask)
    data = values[eligible]
    limit = np.partition(data,k-1)[k-1]
    best = eligible[data<=limit]
    return best[np.argsort(values[best],kind='stable')[:k]]


def select(file,prices,labels,metadata):
    date,m = file.stem.split('_')
    end = pd.Timestamp(date)
    m = int(m)
    with np.load(file) as z:
        names,ssd,eg,lag,diag = (z[c] for c in ('names','ssd','eg','lag','diag'))
        assert 'screened' in z.files
    n = len(names)
    log = prices.loc[(prices.index>rank.offset(end,-m))&(prices.index<=end),names]
    assert log.notna().all().all()
    snapshot = labels.loc[labels.published<log.index[-1],'published'].max()
    tags = labels[labels.published==snapshot].set_index('symbol').industry.reindex(names)
    codes = pd.factorize(tags)[0]
    i,j = indices(n)
    ok = (diag[:,0]>=.05)&(diag[:,1]<.05)
    both = ok[i]&ok[j]
    valid = np.isfinite(eg)
    assert np.array_equal(valid,np.isfinite(ssd))
    info = dict(cutoff=end,months=m,sessions=len(log),first=log.index[0],last=log.index[-1],
                snapshot=snapshot,stocks=n,labels=tags.notna().sum(),pairs=len(i),excluded=(~valid).sum())
    rows = []
    def selected(scope,method,which,adjusted,positions=None):
        y,x = names[i[which]],names[j[which]]
        data = pd.DataFrame(dict(cutoff=end,months=m,scope=scope,method=method,
                                 rank=positions if positions is not None else np.arange(1,len(y)+1),
                                 y=y,x=x,ssd=ssd[which],eg=eg[which],lag=lag[which],
                                 p=rank.eg_pvalue(eg[which]),holm=adjusted,i1=both[which]))
        data['confirmed'] = data.i1 & (data.holm<=.05)
        rows.append(data)

    if m==6 or end==LATEST:
        p = rank.eg_pvalue(eg)
        p[~valid] = 1.
        adjusted = holm(p)
        confirmed = both & (adjusted<=.05)
        eo,er = order_and_rank(eg)
        so,sr = order_and_rank(ssd)
        info.update(raw=(p<.05).sum(),holm=(adjusted<=.05).sum(),confirmed=confirmed.sum())
        for method,order in [('SSD',so),('EG',eo)]:
            ix = order[:200]
            selected('broad',method,ix,adjusted[ix])
            ix = order[both[order]][:20]
            selected('i1',method,ix,adjusted[ix])
        ix = eo[confirmed[eo]]
        if len(ix):
            selected('formal','EG',ix,adjusted[ix],er[ix])
        if m==6:
            # Ranks are relative to the full eligible universe; 0 means numerically excluded.
            er[~valid]=sr[~valid]=0
            path=OUT/'ranks'/(date+'.parquet')
            symbols = pl.Series(names)
            archive = pl.DataFrame(dict(y=symbols.gather(i),x=symbols.gather(j),eg_rank=er,
                                        ssd_rank=sr,eg=eg,ssd=ssd,lag=lag,i1=both,
                                        holm=adjusted,confirmed=confirmed))
            archive.write_parquet(path.with_suffix('.part'),compression='zstd',compression_level=1)
            path.with_suffix('.part').replace(path)
            del archive
        del p,adjusted,eo,er,so,sr
    if end!=LATEST:
        # As in the original experiment, use the same complete stocks for every length.
        longest = max(t for t in rank.MONTHS if rank.offset(end,-t)>=rank.ANCHOR)
        full = prices.loc[(prices.index>rank.offset(end,-longest))&(prices.index<=end),names]
        good = full.notna().all().to_numpy()
        known = (codes>=0)&good
        masks = {'common':good[i]&good[j], 'tagged':known[i]&known[j],
                 'industry':known[i]&known[j]&(codes[i]==codes[j])}
        info.update(common_stocks=good.sum(),tagged_stocks=known.sum())
        for scope,mask in masks.items():
            use = valid & mask
            ix = top(eg,use,20)
            info[scope+'_pairs'] = mask.sum()
            dist = top(ssd,use,20)
            # Exact Holm values for the SSD list also require the rest of this family.
            positions = np.flatnonzero(use)
            p = rank.eg_pvalue(eg[positions])
            adjusted = holm(np.r_[p,np.ones(mask.sum()-len(p))])
            selected(scope,'EG',ix,adjusted[positions.searchsorted(ix)])
            selected(scope,'SSD',dist,adjusted[positions.searchsorted(dist)])
            del p,adjusted
    data = pd.concat(rows,ignore_index=True)
    # Only the actual training window is accessible during spread estimation.
    for side in ['y','x']:
        data['company_'+side] = data[side].map(metadata)
    a,b = log[data.y].to_numpy(),log[data.x].to_numpy()
    ac,bc = a-a.mean(axis=0),b-b.mean(axis=0)
    beta = (ac*bc).sum(axis=0)/(bc*bc).sum(axis=0)
    data['beta']=beta
    data['alpha']=a.mean(axis=0)-beta*b.mean(axis=0)
    residual = a-b*beta-data.alpha.to_numpy()
    data['train_mean']=residual.mean(axis=0)
    data['train_sd']=residual.std(axis=0,ddof=1)
    assert (data.train_sd>0).all()
    return data,info


def main():
    prices=panel()
    labels=pd.read_csv(rank.ROOT/'Data/industry/historical_labels.csv',keep_default_na=False,
                       parse_dates=['published'])
    metadata=pd.read_csv(SCREEN/'screen.csv',keep_default_na=False).set_index('symbol').name
    (OUT/'ranks').mkdir(exist_ok=True)
    rows,counts=[],[]
    files=sorted(CACHE.glob('????-??-??_*.npz'),reverse=True)
    assert len(files)==94
    for file in files:
        data,info=select(file,prices,labels,metadata)
        rows.append(data)
        counts.append(info)
        print(file.stem,len(data),flush=True)
    pd.DataFrame(counts).sort_values(['cutoff','months']).to_csv(OUT/'schedule.csv',index=False)
    df=pd.concat(rows,ignore_index=True)
    df.to_csv(OUT/'lists.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    df[df.scope=='formal'].to_csv(OUT/'confirmed.csv',index=False)
    candidates=df[(df.scope=='broad')&(df.months==6)].copy()
    candidates['eg200']=candidates.method=='EG'
    candidates['ssd100']=(candidates.method=='SSD')&(candidates['rank']<=100)
    for key,value in [('latest',candidates.cutoff==LATEST),('history',candidates.cutoff<LATEST)]:
        a=candidates[value & (candidates.eg200 | candidates.ssd100)].copy()
        group=a.groupby(['cutoff','y','x'])
        for field in ['eg200','ssd100']:
            a[field]=group[field].transform('max')
        for method in ['EG','SSD']:
            a[method.lower()+'_rank']=a['rank'].where(a.method==method)
            a[method.lower()+'_rank']=a.groupby(['cutoff','y','x'])[method.lower()+'_rank'].transform('max')
        a.drop_duplicates(['cutoff','y','x']).drop(columns=['method','rank']).to_csv(
            OUT/(key+'_candidates.csv'),index=False)


if __name__=='__main__':
    main()
