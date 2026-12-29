"""Estimate broad-market eligibility and all-pairs computation from the local daily files."""
from pathlib import Path
import csv
import time
import pandas as pd
import numpy as np
import polars as pl
from scipy.spatial.distance import pdist

from rolling import rank

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results' / 'broad'
UNI = rank.DATA / 'universe'
LEVELS = (0, 1_000_000, 5_000_000, 10_000_000)


def classify():
    # Use text identifiers throughout: NA is Nano Labs, a valid ticker.
    metadata = pd.read_csv(UNI/'universe_stage1.csv', keep_default_na=False,
                           usecols=['symbol','name','exchange','status'])
    audit = pd.read_csv(ROOT/'reports/daily_audit.csv', keep_default_na=False,
                        usecols=['symbol','etf'])
    stocks = audit.merge(metadata, how='left', on='symbol', validate='1:1').fillna('')
    directory = {}
    for file, key in [('nasdaqlisted.txt','Symbol'), ('otherlisted.txt','NASDAQ Symbol')]:
        with (UNI/file).open(encoding='utf-8') as src:
            for row in csv.DictReader(src,delimiter='|'):
                if row.get('ETF') in ('Y','N'):
                    directory[row[key]] = row['Security Name']
    stocks['listed_name'] = stocks.symbol.map(directory).fillna('')
    # Words in issuer names and stand-alone when-issued listings need different treatment.
    name = stocks.name + ' | ' + stocks.listed_name
    name = name.str.replace(r'Preferred (?:Bank|Apartment Communities)|Our Bond, Inc', '',
                            regex=True,case=False)

    def has(pattern):
        return name.str.contains(pattern, case=False)

    flags = {
        'unknown': stocks.name.eq(''),
        'etf_flag': stocks.etf,
        'other_product': has(r'\b(?:ETFs?|ETNs?|ETRACS|E-TRACS|iShares|ProShares|SPDR|WisdomTree|Direxion|UltraPro|NextShares|AlphaDex|Trust Units|HOLDRS|Exchange Traded|Closed.End|Fund|Funds)\b'),
        'investment_vehicle': has(
            r'\b(?:Municipals?|Muni Income|Royalty Trust|NextShares|Tax.Free|Term Trust|'
            r'BlackRock .+Trust|Gabelli .+Trust|Royce .+Trust|Eaton Vance .+Trust|'
            r'Franklin (?:Universal|.+Income) Trust|Invesco .+Trust|GAMCO .+Trust|John Hancock .+Trust|'
            r'Income Trust|Income Securities|Opportunity Trust|Credit Opportunities|'
            r'abrdn .+Investors|Eagle Point (?:Credit|Income)|Pearl Diver Credit|'
            r'Central Securities Corp|Mesabi Trust|L\.?P\.?)\b'
        ) & ~has(r'\b(?:realty|properties|real estate) income trust\b'),
        'non_common': has(r'\b(?:warrants?|wts|units?|rights?(?! to receive)|preferred|preference|pfd|notes?|bonds?|debentures?|debt|mandatory convertible|subordinated|senior securities|capital securities|trust certificates|ex.distribution|contingent value|contra|NTS due|CVR rights)\b') |
                      stocks.symbol.str.contains(r'\.(?:PR|WS|RT|U$|WI$|WD$)') | has(r'\d%|1/\d+th interest'),
        'spac_name': has(r'\b(?:acquisitions?\d*|SPAC|blank check|merger corp|liquidity opportunity vehicle|special opportunities)\b'),
        'review': stocks.exchange.isin(['ARCA','BATS']) & ~has(r'\b(?:common|ordinary)\b')
    }
    stocks['category'] = np.select(list(flags.values()), list(flags), default='equity_candidate')
    return stocks


def inspect_windows(stocks):
    dates = pd.DatetimeIndex(pd.read_csv(UNI/'calendar.csv',parse_dates=['date']).date)
    tickers = pd.Index(stocks.loc[stocks.category=='equity_candidate','symbol'])
    price = np.full((len(dates),len(tickers)), np.nan)
    dollars = np.full_like(price, np.nan)
    seen = set()
    for file in sorted((rank.DATA/'stage1_daily').glob('*.parquet')):
        bars = pl.read_parquet(file,columns=['date','symbol','c','v'])
        symbols = set(bars['symbol'].unique())
        assert seen.isdisjoint(symbols)
        seen.update(symbols)
        bars = bars.filter(pl.col('symbol').is_in(tickers.tolist()) &
                           (pl.col('c')>0) & pl.col('c').is_finite() & (pl.col('v')>0))
        i = dates.get_indexer(pd.to_datetime(bars['date'].to_numpy()))
        j = tickers.get_indexer(bars['symbol'].to_numpy())
        assert (i>=0).all() and (j>=0).all()
        price[i,j] = bars['c'].to_numpy()
        dollars[i,j] = price[i,j]*bars['v'].to_numpy()
    assert seen == set(stocks.symbol)
    ends = [d for d,_ in rank.windows()] + [dates[-1]]
    assert ends[-1] == rank.offset(ends[-2],3)
    records = []
    for end in ends:
        period = (dates>rank.offset(end,-6)) & (dates<=end)
        valid = np.isfinite(price[period]).all(axis=0)
        sample = price[period][:,valid]
        varies = np.ptp(sample,axis=0)>0
        names = tickers[valid][varies]
        values = np.median(dollars[period][:,valid][:,varies],axis=0)
        assert np.isfinite(values).all() and (values>0).all()
        records.append(pd.DataFrame(dict(cutoff=end,first=dates[period][0],last=dates[period][-1],
                                         days=period.sum(),symbol=names,median_usd=values)))
    return pd.concat(records,ignore_index=True), sample[:,varies].T.copy()


def benchmark(latest):
    # Time representative pairs from the latest eligible stocks using the existing BIC kernel.
    rng = np.random.default_rng(6980)
    logp = np.log(latest)
    logp -= logp.mean(axis=1,keepdims=True)
    scaled = latest/latest[:,0,None]
    times = []
    for repeat in range(4):
        start = time.perf_counter()
        ssd = pdist(scaled[:1200],metric='sqeuclidean')
        distance_seconds = time.perf_counter()-start
        start = time.perf_counter()
        total = 0
        for _ in range(4 if repeat==0 else 32):
            i = rng.integers(len(logp), size=1024)
            j = (i+rng.integers(1,len(logp), size=1024))%len(logp)
            y,x = logp[np.minimum(i,j)],logp[np.maximum(i,j)]
            beta = (x*y).sum(axis=1)/(x*x).sum(axis=1)
            stat, _ = rank.residual_adf(y-beta[:,None]*x)
            assert np.isfinite(rank.eg_pvalue(stat)).all()
            total += len(i)
        seconds = time.perf_counter()-start
        if repeat:
            start = time.perf_counter()
            for series in logp[:100]:
                for z in (series,np.diff(series)):
                    rank.adfuller(z, maxlag=rank.LAG, regression='c', autolag='bic', result_object=False)
            diagnostic_seconds = time.perf_counter()-start
            times.append(dict(sessions=latest.shape[1],pairs=total,eg_seconds=seconds,
                              stocks_per_second=100/diagnostic_seconds,
                              eg_pairs_per_second=total/seconds,ssd_pairs=len(ssd),
                              ssd_seconds=distance_seconds,ssd_pairs_per_second=len(ssd)/distance_seconds))
    return pd.DataFrame(times)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    stocks = classify()
    window,latest = inspect_windows(stocks)
    end = window.cutoff.max()
    rows = []
    for level in LEVELS:
        sub = window[window.median_usd>=level]
        history = sub[sub.cutoff<end]
        sizes = sub.groupby('cutoff').size()
        combos = sizes*(sizes-1)//2
        rows.append(dict(min_usd=level,ever=sub.symbol.nunique(),history_unique=history.symbol.nunique(),
                         latest=sizes.iloc[-1],latest_pairs=combos.iloc[-1],
                         historical_min=sizes.iloc[:-1].min(),historical_median=sizes.iloc[:-1].median(),
                         historical_max=sizes.iloc[:-1].max(),history_pairs=combos.iloc[:-1].sum()))
    summary = pd.DataFrame(rows)
    counts = window.groupby('symbol').size()
    stocks['eligible_windows'] = stocks.symbol.map(counts).fillna(0).astype(int)
    current = window[window.cutoff==end].set_index('symbol').median_usd
    stocks['latest_median_usd'] = stocks.symbol.map(current)
    eligible = stocks[stocks.latest_median_usd.notna()].sort_values('latest_median_usd',ascending=False)
    eligible[['symbol','name','exchange','latest_median_usd']].to_csv(OUT/'latest.csv',index=False)
    stocks.to_csv(OUT/'screen.csv',index=False)
    window.to_csv(OUT/'windows.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    summary.to_csv(OUT/'scope.csv',index=False)
    print(stocks.category.value_counts(), summary.to_string(index=False), sep='\n',flush=True)
    times = benchmark(latest)
    print(times.to_string(index=False))
    times.to_csv(OUT/'benchmark.csv',index=False)


if __name__ == '__main__':
    main()
