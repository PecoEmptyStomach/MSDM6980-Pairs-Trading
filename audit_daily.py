"""Validate the original daily bars, reproduce the supplied liquidity screen and summarize coverage."""
from datetime import date, time
import csv
import json

import polars as pl
from prepare import DATA, OUT, quality

UNI = DATA / 'universe'
D, S, C, V = map(pl.col, ['date', 'symbol', 'c', 'v'])


def load_etfs():
    etfs = set()
    for file, key in [('nasdaqlisted.txt','Symbol'), ('otherlisted.txt','NASDAQ Symbol')]:
        with (UNI/file).open(encoding='utf8') as src:
            etfs.update(row[key].strip().upper() for row in csv.DictReader(src, delimiter='|')
                        if row['ETF']=='Y' and row[key])
    return sorted(etfs)


def main():
    cal = pl.read_csv(UNI/'calendar.csv', try_parse_dates=True).with_row_index('seq')
    assets = pl.read_csv(UNI/'universe_stage1.csv', columns=['symbol','status','name','exchange'])
    top = pl.read_csv(UNI/'selected_top1000.csv')
    original = pl.read_csv(UNI/'liquidity_screen.csv')
    assert cal['date'].is_sorted() and cal['date'].n_unique()==len(cal)
    end = cal['date'].max()
    start = end.replace(year=end.year-1)
    sessions = cal.filter(D>start).height
    summaries, checks, split = [], [], []
    recent = D > D.max()-pl.duration(days=365)
    for path in sorted((DATA/'stage1_daily').glob('*.parquet')):
        df = pl.read_parquet(path)
        checks.append(dict(rows=len(df), **quality(df)))
        split.append(df.filter(((S=='AAPL') & D.is_in([date(2020,8,28),date(2020,8,31)]))
                         | ((S=='NVDA') & D.is_in([date(2024,6,7),date(2024,6,10)]))).select(S,D,C))
        df = df.join(cal.select('date','seq'), on='date', how='left').sort(['symbol','date'])
        assert df['seq'].null_count()==0
        summaries.append(df.group_by('symbol').agg(
            (V==0).sum().alias('zero_volume'), (V<0).sum().alias('negative_volume'),
            (pl.col('n')==0).sum().alias('zero_count'),
            D.min().alias('first'),D.max().alias('last'), C.last().alias('last_price'),
            pl.len().alias('rows'), D.n_unique().alias('days'),
            (pl.col('seq').max()-pl.col('seq').min()+1).alias('expected'),
            recent.sum().alias('trailing_days'), (C*V).filter(recent).median().alias('median_dollars'),
            (D>start).sum().alias('common_days'),
            ((D>start)&(C>0)&(V>0)&C.is_finite()).sum().alias('valid_days')
        ))
    s = pl.concat(summaries)
    assert s['symbol'].n_unique()==s.height  # each symbol belongs to one batch
    s = s.join(assets,on='symbol',how='left').with_columns(
        (pl.col('days')/pl.col('expected')).alias('completeness'),
        S.is_in(load_etfs()).alias('etf'), S.is_in(top['symbol'].to_list()).alias('in_top'))
    s.sort('symbol').write_csv(OUT/'daily_audit.csv')
    liquid = s.filter((pl.col('completeness')>=.9)&(pl.col('days')>=500)&(pl.col('trailing_days')>=250)
                       &(pl.col('median_dollars')>0)&(pl.col('first')<=date(2020,6,30))&(pl.col('last_price')>=5))
    ranked = liquid.filter(~pl.col('etf')).sort('median_dollars',descending=True)
    eligible = s.filter((pl.col('valid_days')==sessions)&(pl.col('last_price')>=5)&~pl.col('etf'))
    t = s.filter(pl.col('in_top'))
    def stats(x):
        return dict(symbols=x.height, zero_volume=x['zero_volume'].sum(), negative_volume=x['negative_volume'].sum(),
                    zero_count=x['zero_count'].sum(), inactive=x.filter(pl.col('status')=='inactive').height,
                    full_span=x.filter(pl.col('days')==len(cal)).height,
                    full_recent=x.filter(pl.col('valid_days')==sessions).height,
                    gaps=int((x['expected']-x['days']).sum()),
                    with_gaps=x.filter(pl.col('expected')>pl.col('days')).height,
                    median_coverage=x['completeness'].median(), last_at_end=x.filter(pl.col('last')==end).height)
    result = dict(start=cal['date'].min(),end=end, sessions=len(cal), early_closes=cal.filter(pl.col('close')==time(13)).height,
                  files=len(checks), **pl.DataFrame(checks).sum().row(0,named=True),
                  duplicates=int((s['rows']-s['days']).sum()), unknown_symbols=s['status'].null_count(),
                  assets=assets.height, no_bars=assets.join(s,on='symbol',how='anti').height,
                  daily=stats(s),top=stats(t), before_etf=len(liquid), ranked=len(ranked),
                  eligible_diff=len(set(ranked['symbol'])^set(original['symbol'])),
                  same_order=ranked['symbol'].to_list()==original['symbol'].to_list(),
                  top_diff=len(set(ranked.head(1000)['symbol'])^set(top['symbol'])),
                  cutoff=t['median_dollars'].min(), median=t['median_dollars'].median(),
                  common_start=cal.filter(D>start)['date'].min(), common_sessions=sessions,
                  common_non_etf_5usd=len(eligible),
                  split_examples=pl.concat(split).sort(['symbol','date']).to_dicts())
    print(json.dumps(result,default=str,indent=2))
    (OUT/'daily_summary.json').write_text(json.dumps(result,default=str,indent=2)+'\n')


if __name__=='__main__':
    main()
