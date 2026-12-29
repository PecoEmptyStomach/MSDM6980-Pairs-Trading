"""Post-selection checks for repeated share classes and quarter dependence."""
import pandas as pd
import numpy as np
from rolling.broad_rank import OUT
from rolling import convergence as cv, pool_size

# Manually identified share classes in the published lists, only for sensitivity analysis.
CLASSES = {'BRK.A BRK.B','GOOG GOOGL','UA UAA','FOX FOXA','LLYVA LLYVK','FWONA FWONK',
           'Z ZG','LBTYA LBTYK','NWS NWSA','UHAL UHAL.B','LEN LEN.B','HEI HEI.A','RDS.A RDS.B'}


def main():
    data=pd.read_csv(OUT/'outcomes.csv.gz')
    d=data[(data.scope=='broad')&(data.horizon==3)].copy()
    d['shared']=(d.y+' '+d.x).isin(CLASSES)
    fresh=d[~d.shared].sort_values('rank').copy()
    fresh['rank']=fresh.groupby(['cutoff','method']).cumcount()+1
    rows=[]
    rng=np.random.default_rng(6980)
    ix=((rng.integers(0,26,(10000,7,1))+np.arange(4))%26).reshape(10000,28)[:,:26]
    for k in [20,100]:
        for scope,table in [('original',d),('exclude_classes',fresh)]:
            group=table[table['rank']<=k].copy()
            assert group.groupby(['cutoff','method']).size().eq(k).all()
            valid=group.status!='missing'
            group.loc[valid,'adf_holm']=group[valid].groupby(['cutoff','method']).adf_p.transform(pool_size.holm_adjust)
            summary=cv.totals(group,['method'])
            q=cv.totals(group,['cutoff','method'])
            def resample(method):
                frame=q[q.method==method].sort_values('cutoff')
                return frame.unresolved.values[ix].sum(axis=1)/frame.triggered.values[ix].sum(axis=1)
            lo,hi=np.quantile(resample('SSD')-resample('EG'),[.025,.975])
            rows.append(summary.assign(size=k,scope=scope,ssd_minus_eg_low=lo,ssd_minus_eg_high=hi,
                                       same_class_records=group.groupby('method').shared.sum().values))
    pd.concat(rows).to_csv(OUT/'sensitivity.csv',index=False)


if __name__=='__main__':
    main()
