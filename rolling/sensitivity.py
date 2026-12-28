"""Hold the spread fitting window constant when comparing formation lengths."""
import numpy as np
import pandas as pd
from convergence import BASE,OUT,evaluate,totals,offset,DIMS


def main():
    data=pd.read_csv(OUT/'pairs.csv.gz',parse_dates=['cutoff'])
    d=data[data.matched & (data['sample']=='rank')]
    price=np.log(pd.read_csv(BASE/'prices.csv',index_col=0,parse_dates=True))
    records=[]
    for (end,h),frame in d.groupby(['cutoff','horizon']):
        learn=price.loc[(price.index>offset(end,-6))&(price.index<=end)]
        val=price.loc[(price.index>end)&(price.index<=offset(end,h))]
        idx={s:i for i,s in enumerate(learn)}
        train,test=learn.to_numpy(),val.to_numpy()
        saved={}
        for row in frame.itertuples():
            pair=row.y,row.x
            if pair not in saved:
                j=[idx[s] for s in pair]
                y,x=train[:,j].T
                b,c=np.linalg.lstsq(np.column_stack([x,np.ones(len(x))]),y,rcond=None)[0]
                e=y-b*x-c
                a,v=test[:,j].T
                saved[pair]=evaluate((a-b*v-c)/e.std(ddof=1),val.index)
            obs=saved[pair]
            if row.months==6:
                assert obs['status']==row.status
                if row.status!='missing':
                    np.testing.assert_allclose(obs['adf_stat'],row.adf_stat,rtol=1e-7,atol=1e-9)
            records.append(dict(cutoff=end,horizon=h,months=row.months,scope=row.scope,method=row.method,**obs))
    ref=pd.DataFrame(records)
    keys=['cutoff','horizon']+DIMS
    from statsmodels.stats.multitest import multipletests
    ok=ref.status!='missing'
    ref.loc[ok,'adf_holm']=ref[ok].groupby(keys).adf_p.transform(lambda p:multipletests(p,method='holm')[1])
    totals(ref,['horizon']+DIMS).to_csv(OUT/'fixed6.csv',index=False)
    totals(ref,['horizon','months']).to_csv(OUT/'fixed6_by_months.csv',index=False)
    totals(d[d.beta>0],['horizon']+DIMS).to_csv(OUT/'positive_beta.csv',index=False)


if __name__=='__main__':
    main()
