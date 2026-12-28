"""Evaluate archived pair rankings. No trading positions, signals, or returns."""
import json
import numpy as np
import pandas as pd
import polars as pl
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.multitest import multipletests
if __package__:
    from .rank import ROOT, OUT as BASE, K, offset
else:
    from rank import ROOT, OUT as BASE, K, offset

OUT = ROOT/'results/final'
DIMS = ['months','scope','method']
H = [1,3,6]


def events(z):
    """Each excursion starts outside the band and ends on the next touch/cross.
    A later excursion may start from the following observation. Days are zero-based.
    """
    opened = None
    completed = []
    for day,value in enumerate(z):
        if opened is None:
            if abs(value)>2:
                opened = day
        elif value*z[opened]<=0:
            completed.append((opened,day))
            opened = None
    return completed,opened


def evaluate(z,days):
    if not np.isfinite(z).all():
        return {'status':'missing'}
    done,last = events(z)
    status = 'returned' if done else ('no_trigger' if last is None else 'unresolved')
    nz = z[z!=0]
    crosses = int((nz[:-1]*nz[1:]<0).sum())
    first = done[0][0] if done else last
    # ADF with intercept, one lag fixed across horizons. No validation-window hedge refit.
    adf = adfuller(z, regression='c', maxlag=1, autolag=None, result_object=False)
    return dict(status=status,first_trigger=days[first] if first is not None else pd.NaT,
                first_return=days[done[0][1]] if done else pd.NaT,
                completed=len(done),duration_sum=sum(b-a for a,b in done),
                completed_days='|'.join(str(b-a) for a,b in done),
                censored=int(last is not None),pending_from=days[last] if last is not None else pd.NaT,
                censored_days=len(z)-1-last if last is not None else np.nan,
                crossings=crosses,cross60=60*crosses/len(z),
                adf_stat=adf[0],adf_p=adf[1],adf_cv5=adf[4]['5%'],
                adf_pass=int(adf[0]<adf[4]['5%']))


def select(ranks,scope):
    base = ranks if scope=='all' else ranks[ranks.same]
    choices = {}
    for name,score in [('SSD','ssd'),('EG','eg')]:
        s = base.sort_values(score,kind='stable')
        choices['rank',name] = s.head(K)
        choices['i1',name] = s[s.i1].head(K)
        if name=='EG':
            choices['confirmed',name] = s[s.i1 & (s['holm_'+scope]<=.05)]
    return choices


def run():
    prices = np.log(pd.read_csv(BASE/'prices.csv',index_col=0,parse_dates=True))
    us = pd.read_csv(BASE/'universe.csv',parse_dates=['cutoff'])
    schedule = pd.read_csv(BASE/'schedule.csv',parse_dates=['cutoff','start','last','snapshot'])
    dates, values = prices.index, prices.to_numpy()
    idx = {v:i for i,v in enumerate(prices)}
    records,calendar = [],[]
    for w in schedule.itertuples():
        end = w.cutoff
        meta = us[us.cutoff==end].set_index('symbol')
        ranks = pd.DataFrame(pl.read_parquet(BASE/'ranks'/f'{w.key}.parquet').to_dict(as_series=False))
        assert w.snapshot<w.last<=end and len(meta)==200 and len(ranks)==19900
        chosen = [(scope,sample,method,top) for scope in ['all','industry']
                  for (sample,method),top in select(ranks,scope).items()]
        start = dates.searchsorted(w.start)
        stop = dates.searchsorted(end,side='right')
        assert stop-start==w.n and dates[stop-1]==w.last
        horizons = [h for h in H if offset(end,h)<=dates[-1]]
        for h in horizons:
            right = dates.searchsorted(offset(end,h),side='right')
            days = dates[stop:right]
            assert days[0]>end and len(days)>=18
            info = dict(key=w.key,months=w.months,cutoff=end,horizon=h,first=days[0],last=days[-1],
                        sessions=len(days),matched=bool(w.common and 6 in horizons))
            calendar.append(info)
            cache = {}
            for scope,sample,method,top in chosen:
                for pos,r in enumerate(top.itertuples(),1):
                    if r.Index not in cache:
                        # Use the formation-period log OLS coefficients stored for every candidate,
                        # including those picked by SSD. Estimate dispersion strictly before validation.
                        y,x = values[start:right,[idx[r.y],idx[r.x]]].T
                        errors = y-r.alpha-r.beta*x
                        mu = errors[:w.n].mean()
                        sd = errors[:w.n].std(ddof=1)
                        assert abs(mu)<1e-9 and sd>0
                        z = (errors[w.n:]-mu)/sd
                        cache[r.Index] = dict(train_sd=sd,**evaluate(z,days))
                    records.append(dict(info,scope=scope,method=method,sample=sample,rank=pos,
                        y=r.y,x=r.x,company_y=meta.at[r.y,'company'],company_x=meta.at[r.x,'company'],
                        industry_y=meta.at[r.y,'industry'],industry_x=meta.at[r.x,'industry'],
                        ssd=r.ssd,eg=r.eg,p_eg=r.p,holm_eg=getattr(r,'holm_'+scope),i1=r.i1,
                        alpha=r.alpha,beta=r.beta,**cache[r.Index]))
    d = pd.DataFrame(records)
    # Additional multiplicity check per validation list, separate from EG screening.
    def holm(p):
        return multipletests(p,alpha=.05,method='holm')[1]
    usable = d.status!='missing'
    d.loc[usable,'adf_holm'] = d[usable].groupby(['key','scope','method','sample','horizon']).adf_p.transform(holm)
    return d,pd.DataFrame(calendar)


def totals(data,keys):
    """Pool pair-window counts, not percentages. Missing records never become failures."""
    a = data.assign(missing=data.status.eq('missing'),no_trigger=data.status.eq('no_trigger'),
                    returned=data.status.eq('returned'),unresolved=data.status.eq('unresolved'),
                    adf_adjusted=data.adf_holm.le(.05),triggered=data.status.isin(['returned','unresolved']))
    by = a.groupby(keys,sort=True)
    t = by[['missing','no_trigger','triggered','returned','unresolved','completed','duration_sum',
            'censored','adf_pass','adf_adjusted']].sum().astype(int)
    t['origins'] = by.cutoff.nunique()
    t['selected'] = by.size()
    t['valid'] = t.selected-t.missing
    t['ncr'] = t.unresolved/t.triggered
    t['unresolved_all'] = t.unresolved/t.valid
    t['avg_days'] = t.duration_sum/t.completed
    t['cross60'] = by.cross60.mean()
    t['adf_rate'] = t.adf_pass/t.valid
    assert (t.valid==t.no_trigger+t.returned+t.unresolved).all()
    assert (t.censored>=t.unresolved).all() and (t.completed>=t.returned).all()
    return t.reset_index()


def save(d,calendar):
    OUT.mkdir(exist_ok=True)
    d.to_csv(OUT/'pairs.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    calendar.to_csv(OUT/'calendar.csv',index=False)
    rank = d[d['sample']=='rank'].copy()
    shared = rank[rank.matched].copy()
    assert len(shared)==19*16*K*3
    fullkeys = ['horizon']+DIMS
    totals(rank,fullkeys).to_csv(OUT/'available.csv',index=False)
    totals(shared,fullkeys).to_csv(OUT/'matched.csv',index=False)
    totals(rank,['cutoff']+fullkeys).to_csv(OUT/'by_origin.csv',index=False)
    totals(d[(d['sample']=='i1')&d.matched],fullkeys).to_csv(OUT/'i1.csv',index=False)
    totals(d[d['sample']=='confirmed'],['matched','horizon','scope']).to_csv(OUT/'confirmed.csv',index=False)
    for dim in ['method','months','scope']:
        totals(shared,['horizon',dim]).to_csv(OUT/f'by_{dim}.csv',index=False)
    shared['phase'] = shared.cutoff.map({x:'AB'[k%2] for k,x in enumerate(sorted(shared.cutoff.unique()))})
    totals(shared[shared.horizon==6],['phase']+DIMS).to_csv(OUT/'nonoverlap.csv',index=False)
    # Hold trigger cohort fixed: first-month triggers only and six full months of observations.
    ids = ['key','scope','method','y','x']
    triggered = shared[(shared.horizon==1)&shared.first_trigger.notna()][ids]
    complete = shared[(shared.horizon==6)&(shared.status!='missing')][ids]
    linked = shared.merge(triggered.merge(complete,on=ids),on=ids,validate='many_to_one')
    assert linked.first_trigger.notna().all()
    totals(linked,['horizon','method']).to_csv(OUT/'first_month.csv',index=False)
    # Within the 3-month evaluation show all 20 common quarters from the original study.
    q = rank[(rank.horizon==3)&(rank.cutoff>=pd.Timestamp('2021-12-21'))]
    totals(q,DIMS).to_csv(OUT/'quarterly.csv',index=False)
    totals(q.assign(year=q['last'].dt.year),['year','method']).to_csv(OUT/'years.csv',index=False)
    print('lists',len(calendar)*4,'matched records',len(shared),'all rank records',len(rank))


if __name__=='__main__':
    save(*run())
