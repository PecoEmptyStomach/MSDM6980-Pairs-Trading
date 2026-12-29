"""Freeze each pair's formation spread, then evaluate 1/3/6 forward months."""
import pandas as pd
from rolling import convergence as cv, pool_size, rank
from rolling.broad_select import OUT, LATEST, panel


def evaluate(lists, price):
    loc = {ticker:k for k,ticker in enumerate(price.columns)}
    results = []
    for (end,months),frame in lists.groupby(['cutoff','months']):
        if end==LATEST:
            continue
        for h in cv.H:
            stop = rank.offset(end,h)
            if stop>price.index[-1]:
                continue
            test = price.loc[(price.index>end)&(price.index<=stop)]
            assert test.index[0]>end and test.index[-1]<=stop
            a = test.to_numpy()
            scored = {}
            for r in frame.itertuples():
                key = (r.y,r.x)
                if key not in scored:
                    z = (a[:,loc[r.y]]-r.alpha-r.beta*a[:,loc[r.x]]-r.train_mean)/r.train_sd
                    scored[key] = cv.evaluate(z,test.index)
                results.append(dict(cutoff=end,months=months,horizon=h,first=test.index[0],last=test.index[-1],
                                    scope=r.scope,method=r.method,rank=r.rank,y=r.y,x=r.x,confirmed=r.confirmed,
                                    sessions=len(test),**scored[key]))
    data = pd.DataFrame(results)
    valid = data.status!='missing'
    keys = ['cutoff','months','horizon','scope','method']
    data.loc[valid,'adf_holm'] = data[valid].groupby(keys).adf_p.transform(pool_size.holm_adjust)
    return data


def main():
    lists = pd.read_csv(OUT/'lists.csv.gz',parse_dates=['cutoff'],keep_default_na=False)
    data = evaluate(lists,panel())
    data.to_csv(OUT/'outcomes.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    main = data[data.scope=='broad'].copy()
    assert len(main)==30800 and main.months.eq(6).all()
    # Import the unchanged pool-size summaries and bootstrap, redirecting all writes.
    pool_size.DEST = OUT
    pool_size.aggregate(main)
    other = data[data.scope!='broad']
    keys = ['horizon','scope','months','method']
    cv.totals(other,keys).to_csv(OUT/'available.csv',index=False)
    matched = other[other.cutoff.between('2021-12-21','2026-06-21')]
    cv.totals(matched,keys).to_csv(OUT/'matched.csv',index=False)
    fixed = matched[matched.scope.isin(['common','tagged','industry'])]
    assert len(fixed)==19*4*3*2*20*3
    cv.totals(fixed,['horizon','scope','months']).to_csv(OUT/'lengths.csv',index=False)
    cv.totals(fixed,['horizon','scope']).to_csv(OUT/'scopes.csv',index=False)
    for subset,title in [(main[main['rank']<=20],'top20'),(main,'top200')]:
        quarter = subset[subset.horizon==3]
        cv.totals(quarter.assign(year=quarter['last'].dt.year),['year','method']).to_csv(
            OUT/(title+'_years.csv'),index=False)
    union = main[(main.method=='EG')|(main['rank']<=100)].drop_duplicates(['cutoff','horizon','y','x'])
    half = union[union.horizon==6].copy()
    half['phase']=half.cutoff.rank(method='dense').astype(int)%2
    cv.totals(half,['phase']).to_csv(OUT/'staggered.csv',index=False)


if __name__=='__main__':
    main()
