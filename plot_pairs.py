"""Plot the two ranking leaders and the highest EG-ranked shared pair."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ['MPLCONFIGDIR'] = str(ROOT/'tmp'/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd


def main():
    prices = pd.read_csv(ROOT/'results/daily_close.csv', index_col=0, parse_dates=True)
    eg = pd.read_csv(ROOT/'results/cointegration.csv')
    shared = eg[(eg.distance_rank<=20) & (eg.eg_rank<=20)]
    examples = [('距离第一', eg.loc[eg.distance_rank.idxmin()])]
    if len(shared):
        examples.append(('共同入榜', shared.iloc[0]))
    examples.append(('协整统计量第一', eg.iloc[0]))
    font = fm.FontProperties(fname=str(ROOT/'fonts/chart.ttf') if (ROOT/'fonts/chart.ttf').exists() else fm.findfont(fm.FontProperties(family=['Hiragino Sans GB','Microsoft YaHei','Noto Sans CJK SC','SimHei']), fallback_to_default=False))
    ink, muted, a, b = '#152f43', '#4b6576', '#006c74', '#d46528'
    fig, axes = plt.subplots(len(examples), 2, figsize=(12,8.4))
    fig.subplots_adjust(left=.175,right=.97,top=.824,bottom=.115,wspace=.18,hspace=.42)
    def label(x,y,s,size,color=ink):
        fig.text(x,y,s,fontproperties=font,fontsize=size,color=color,va='center')
    label(.032,.95,'同一形成期内，价格路径与协整残差给出不同排名',20)
    label(.033,.902,'MSDM 6980    /    2025-12-22 至 2026-12-21    /    251 个交易日    /    19,900 对',11,muted)
    label(.175,.856,'归一化收盘价（首日 = 100）',12)
    label(.605,.856,'对数价格回归残差（× 100）',12)
    for i,(title,r) in enumerate(examples):
        ax, res = axes[i]
        y,x = prices[r.y],prices[r.x]
        pos = ax.get_position()
        base = pos.y1-.016
        label(.033,base,title,10,muted)
        label(.033,base-.041,r.y,14,a)
        label(.033,base-.075,r.x,14,b)
        label(.033,base-.122,f'SSD   #{r.distance_rank:,}',10)
        label(.033,base-.149,f'EG     #{r.eg_rank:,}',10)
        for series,color in [(y,a),(x,b)]:
            ax.plot(series.index,100*series/series.iloc[0],color=color,lw=1.45,alpha=.9)
        residual = 100*(np.log(y)-r.intercept-r.beta*np.log(x))
        res.axhline(0,color='#8b9fac',lw=.85)
        res.plot(residual.index,residual,color='#36568b',lw=1.25)
        res.text(1,1.035,f'β = {r.beta:.3f}     p = {r.p_raw:.6f}',transform=res.transAxes,
                 ha='right',color=muted,fontsize=9.5)
        for axis in (ax,res):
            axis.spines[:].set_visible(False)
            axis.grid(axis='y',lw=.6,color='#dce4e8')
            axis.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1,4,7,10,12]))
            axis.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            axis.tick_params(length=0,pad=5,labelsize=9,colors=muted)
            axis.set_xlim(prices.index[0],prices.index[-1])
            axis.margins(y=.10)
    label(.033,.036,'各图纵轴独立。图中 p 为未经校正的协整检验值，三对均未通过 5% Holm 校正。',10,muted)
    fig.savefig(ROOT/'reports/pair_examples.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    main()
