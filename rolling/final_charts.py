"""Plots for the final four-metric report, based only on frozen results."""
import os
if __package__:
    from .convergence import BASE,ROOT,OUT
else:
    from convergence import BASE,ROOT,OUT
os.environ['MPLCONFIGDIR'] = str(ROOT/'tmp/mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.ticker import PercentFormatter
import pandas as pd
import numpy as np

font = str(ROOT/'fonts/chart.ttf') if (ROOT/'fonts/chart.ttf').exists() else fm.findfont(fm.FontProperties(family=['Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC','SimHei']), fallback_to_default=False)
fm.fontManager.addfont(font)
ink,gray,teal,rust = '#152f43','#496074','#00746e','#be491c'
plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),'font.weight':300,
                     'axes.titleweight':300,'text.color':ink,'xtick.color':gray,'ytick.color':gray,
                     'axes.unicode_minus':False,'font.size':11})
REPORT = ROOT/'reports'


def figure(height):
    fig,axs=plt.subplots(1,2,figsize=(10,height))
    fig.subplots_adjust(left=.06,right=.983,top=.8,bottom=.16,wspace=.24)
    for ax in axs:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.6,color='#dae2e6')
    return fig,axs


def cases():
    df=pd.read_csv(OUT/'pairs.csv.gz')
    df=df.query("cutoff=='2021-12-21' and horizon==3 and months==6 and method=='EG' and scope=='all' and sample=='rank'")
    logp=np.log(pd.read_csv(BASE/'prices.csv',index_col=0))
    fig,axs=figure(2.65)
    for ax,tick,label,color in zip(axs,['CAT','NKE'],['卡特彼勒与联邦快递（CAT / FDX）','耐克与联合太平洋铁路（NKE / UNP）'],[teal,rust]):
        row=df[df.y==tick].iloc[0]
        z=(logp[row.y]-row.alpha-row.beta*logp[row.x]).loc[row['first']:row['last']]/row.train_sd
        ax.axhspan(-2,2,color='#eff5f5')
        ax.axhline(0,color=ink,lw=.9)
        for y in (-2,2):
            ax.axhline(y,color='#889da5',lw=.85,ls='--')
        ax.plot(np.arange(len(z)),z.values,lw=1.6,color=color)
        for day in (row.first_trigger,row.first_return):
            if pd.notna(day):
                i=z.index.get_loc(day)
                ax.scatter(i,z.iloc[i],s=45,color=color,edgecolor='white',zorder=4)
        ax.set_title(label,loc='left',fontsize=12,pad=11,color=ink)
        ax.set_xticks([0,19,39,60],['第 1 日','20','40','61'])
        ax.set_xlim(-1,61)
        lo=min(-2,int(np.floor(z.min()/2)*2))
        hi=max(2,int(np.ceil(z.max()/2)*2))
        ax.set_yticks(np.arange(lo,hi+1,2))
        ax.set_ylim(lo-.4,hi+.4)
    fig.savefig(REPORT/'convergence_cases.png',dpi=185)
    plt.close(fig)


def compare():
    fig,axs=figure(2.8)
    by=pd.read_csv(OUT/'by_method.csv')
    by2=pd.read_csv(OUT/'by_months.csv')
    for ax,tab,groups,key,x in [(axs[0],by,['EG','SSD'],'method','horizon'),
                                (axs[1],by2,[3,6],'horizon','months')]:
        for val,color,marker in zip(groups,[teal,rust],['o','s']):
            df=tab[tab[key]==val].sort_values(x)
            label=({3:'验证 3 个月',6:'验证 6 个月','EG':'协整排名法','SSD':'距离法'})[val]
            ax.plot(range(len(df)),100*df.ncr,marker=marker,color=color,lw=2,label=label)
            for i,y in enumerate(100*df.ncr):
                dy=5.4 if val in (3,'SSD') else -5.6
                ax.text(i,y+dy,f'{y:.1f}',ha='center',va='center',color=color,fontsize=10)
        ax.set_xticks(range(len(df)),[('验证 ' if x=='horizon' else '形成 ')+str(i)+' 月' for i in df[x]])
        ax.set_xlim(-.28,len(df)-.72)
        ax.set_ylim(25,103)
        ax.set_yticks([40,60,80])
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.legend(ncol=2,frameon=False,bbox_to_anchor=(0,1.02),loc='lower left',borderaxespad=0)
    fig.savefig(REPORT/'nonconvergence.png',dpi=185)
    plt.close(fig)


if __name__=='__main__':
    import sys
    if '--cases' in sys.argv:
        cases()
    compare()
