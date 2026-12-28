"""Independent checks and paired, quarter-block sensitivity intervals."""
import json
import numpy as np
import pandas as pd
import polars as pl
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller

from convergence import BASE,OUT,DIMS,events,totals
from rank import ROOT,offset


def check(d):
    assert events([0,2,-2,0])==([],None)
    assert events([-2.1,-1,0,3,1,-3,2.1])==([(0,2),(3,5)],6)
    assert events([2.2,2.6,2.8,1.0])==([],0)
    assert events([0,0,-2.3])==([],2)
    schedule=pd.read_csv(BASE/'schedule.csv',parse_dates=['start','cutoff','last','snapshot'])
    cal=pd.read_csv(OUT/'calendar.csv',parse_dates=['cutoff','first','last'])
    assert (cal['first']>cal.cutoff).all()
    assert (cal.groupby('horizon').size().to_list()==[92,92,88])
    assert cal[cal.matched].cutoff.nunique()==19
    assert len(d)==272*4*20 and d[d.matched].shape[0]==19*16*20*3
    assert d.groupby(['key','method','scope','horizon']).size().eq(20).all()
    assert not d.duplicated(['key','method','scope','horizon','y','x']).any()
    assert (d[d.scope=='industry'].industry_y==d[d.scope=='industry'].industry_x).all()
    a=d[d.status!='missing']
    assert (a.completed.ge(1)==a.status.eq('returned')).all()
    assert (a.censored.eq(1)==a.pending_from.notna()).all()
    assert (a.first_trigger.notna()==a.status.ne('no_trigger')).all()
    assert (a[a.status=='unresolved'].censored==1).all()
    assert (a.adf_stat.lt(a.adf_cv5)==a.adf_pass).all()
    assert a.groupby(['key','scope','method','y','x']).first_trigger.nunique().max()<=1
    assert a.groupby(['key','scope','method','y','x']).first_return.nunique().max()<=1
    u=pd.read_csv(BASE/'universe.csv')
    price=np.log(pd.read_csv(BASE/'prices.csv',index_col=0,parse_dates=True))
    raw,flags=[],[]
    # Compare every archived list and independently score one name pair per list/horizon.
    n=0
    for w in schedule.itertuples():
        r=pd.DataFrame(pl.read_parquet(BASE/'ranks'/f'{w.key}.parquet').to_dict(as_series=False))
        names=u[u.cutoff==str(w.cutoff.date())]
        assert w.snapshot<w.last and len(names)==200 and names.published.eq(str(w.snapshot.date())).all()
        assert len(r)==19900 and (r.y<r.x).all() and not r.duplicated(['y','x']).any()
        raw.append(r.p.to_numpy())
        flags.append(r.i1.to_numpy())
        for (scope,method,h),group in d[d.key==w.key].groupby(['scope','method','horizon']):
            source=r if scope=='all' else r[r.same]
            top=source.nsmallest(20,'ssd' if method=='SSD' else 'eg')
            assert list(zip(top.y,top.x))==list(zip(group.y,group.x))
            row=group.iloc[0]
            xy=price[[row.y,row.x]]
            train=xy.loc[w.start:w.last]
            test=xy.loc[(price.index>w.cutoff)&(price.index<=offset(w.cutoff,h))]
            assert len(train)==w.n and len(test)==row.sessions
            if test.isna().any().any():
                assert row.status=='missing'
                continue
            y,x=train.to_numpy().T
            b,c=np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]),y,rcond=None)[0]
            z=((test[row.y]-c-b*test[row.x])/(y-c-b*x).std(ddof=1)).values
            ref=adfuller(z,regression='c',maxlag=1,autolag=None,result_object=False)
            np.testing.assert_allclose([b,c,ref[0],ref[1],60*np.sum(z[1:]*z[:-1]<0)/len(z)],
                        [row.beta,row.alpha,row.adf_stat,row.adf_p,row.cross60],rtol=1e-7,atol=1e-9)
            start=0
            durations=[]
            pending=0
            while start<len(z):
                trig=np.flatnonzero(abs(z[start:])>2)
                if not len(trig):
                    break
                i=start+trig[0]
                ret=np.flatnonzero(z[i+1:]*z[i]<=0)
                if not len(ret):
                    pending=1
                    break
                durations.append(int(ret[0])+1)
                start=i+durations[-1]+1
            assert (len(durations),sum(durations),pending)==(row.completed,row.duration_sum,row.censored)
            n+=1
    pooled=multipletests(np.concatenate(raw),method='holm')[0] & np.concatenate(flags)
    audit=dict(tests=len(pooled),global_holm_i1=int(pooled.sum()),
               global_holm_i1_common20=int(pooled[np.repeat(schedule.common,19900)].sum()),
               train_eg_checked=int(schedule.checked.sum()),lists_checked=len(cal)*4,
               independent_rechecks=n,rank_rows=len(d),checks='passed')
    print(audit)
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')


def compare(d):
    # All ratios are recomputed from counts in each block sample, not averaged across pairs.
    m=d[d.matched].copy()
    origins=sorted(m.cutoff.unique())
    rng=np.random.default_rng(6980)
    ix=((rng.integers(0,19,(10000,5,1))+np.arange(4))%19).reshape(10000,20)[:,:19]
    rows=[]
    for h,frame in m.groupby('horizon'):
        for name,field,left,right in [('SSD-EG','method','SSD','EG'),
                                      ('industry-all','scope','industry','all'),
                                      ('24-6','months',24,6)]:
            t=totals(frame,['cutoff',field])
            def series(col,key):
                return t[t[field]==key].set_index('cutoff').loc[origins,col].to_numpy()
            for metric,num,den in [('ncr','unresolved','triggered'),('avg_days','duration_sum','completed'),
                                   ('cross60','cross60','valid'),('adf_rate','adf_pass','valid')]:
                def get(k,which):
                    a=series(num,k)
                    b=series(den,k)
                    if metric=='cross60':
                        a=a*b
                    return a[which].sum(axis=-1)/b[which].sum(axis=-1)
                def diff(which):
                    return get(left,which)-get(right,which)
                lo,hi=np.quantile(diff(ix),[.025,.975])
                rows.append([h,name,metric,diff(slice(None)),lo,hi,diff(slice(0,None,2)),diff(slice(1,None,2))])
    pd.DataFrame(rows,columns=['horizon','contrast','metric','difference','low','high','odd','even']).to_csv(
        OUT/'comparisons.csv',index=False)


if __name__=='__main__':
    data=pd.read_csv(OUT/'pairs.csv.gz')
    rank=data[data['sample']=='rank']
    check(rank)
    compare(rank)
