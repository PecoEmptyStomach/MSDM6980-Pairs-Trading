"""Build the expanded-universe figure alongside the new report."""
import numpy as np
import pandas as pd
from rolling.broad_rank import OUT, ROOT
from rolling.final_charts import figure, plt, teal, rust, ink, PercentFormatter

def main():
    fig, (ax, right) = figure(2.88)
    fig.subplots_adjust(left=.055,right=.98,top=.74,bottom=.16,wspace=.26)
    old = pd.read_csv(ROOT/'results/pools/quality.csv')
    new = pd.read_csv(OUT/'quality.csv')
    matched = pd.read_csv(OUT/'matched.csv')
    x=np.arange(2)
    for i,(method,name,color) in enumerate([('SSD','距离法',teal),('EG','协整法',rust)]):
        values = [100*t.loc[(t.horizon==3)&(t.method==method)&(t['size']==20),'ncr'].item()
                  for t in (old,new)]
        bars = ax.bar(x+(i-.5)*.32,values,width=.30,label=name,color=color)
        ax.bar_label(bars,fmt='%.1f%%',color=color,fontsize=10,padding=2)
        series = matched[(matched.scope=='common')&(matched.method==method)&
                         (matched.horizon==3)].sort_values('months')
        right.plot(range(4),100*series.ncr,color=color,marker=['o','s'][i],lw=2,label=name)
        for k,y in enumerate(100*series.ncr):
            right.text(k,y+(-4.4 if i==0 else 4.0),f'{y:.1f}%',ha='center',va='center',
                       color=color,fontsize=9.5)
    ax.set_xticks(x,['原标普样本','扩展股票池'])
    right.set_xticks(range(4),['6 个月','12 个月','18 个月','24 个月'])
    ax.set_ylim(0,74)
    ax.set_yticks([0,20,40,60])
    right.set_ylim(38,82)
    right.set_yticks([40,50,60,70,80])
    right.set_xlim(-.32,3.32)
    for a,title in [(ax,'更换股票池  ·  26 季'),(right,'改变形成期  ·  19 个共同起点')]:
        a.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        a.set_title(title,loc='left',fontsize=12,color=ink,pad=22)
        a.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=2,frameon=False,
                 fontsize=9,borderaxespad=0)
    fig.savefig(ROOT/'reports/turnover5m.png',dpi=200)
    plt.close(fig)


if __name__=='__main__':
    main()
