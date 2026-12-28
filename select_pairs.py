"""MSDM 6980. One daily formation window, two independent pair rankings."""
import json
import time
import zipfile
from datetime import date
from importlib.metadata import version

import numpy as np
import pandas as pd
import polars as pl
from scipy.spatial.distance import pdist
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller, coint

from audit_daily import UNI, load_etfs
from prepare import DATA, ROOT, ZIP, prepare

END = date(2026, 12, 21)
START_EXCLUSIVE = END.replace(year=END.year - 1)
SIZE, TOP = 200, 20
ALPHA, MAX_LAG = 0.05, 5
OUT = ROOT / 'results'


def load_panel():
    """Read four daily columns once. Require matching dates and no imputation."""
    with zipfile.ZipFile(ZIP) as archive:
        prepare(archive)  # skip existing daily files, no minute data
    window = pl.col('date').is_between(START_EXCLUSIVE, END, closed='right')
    dates = pl.read_csv(UNI/'calendar.csv', try_parse_dates=True).filter(window)['date']
    assert dates.is_sorted() and dates.n_unique() == len(dates) and dates[-1] == END
    bars = (pl.scan_parquet(DATA/'stage1_daily/*.parquet')
            .select('date', 'symbol', 'c', 'v').filter(window).collect())
    assert bars['date'].unique().sort().equals(dates)
    c, v = pl.col('c'), pl.col('v')
    summary = bars.group_by('symbol').agg(
        pl.len().alias('rows'), pl.col('date').n_unique().alias('days'),
        ((c > 0) & c.is_finite() & (v > 0)).sum().alias('valid_days'),
        c.filter(pl.col('date') == END).first().alias('last_close'),
        (c * v).median().alias('median_dollar_volume'))
    assert (summary['rows'] == summary['days']).all()
    eligible = summary.filter((pl.col('valid_days') == len(dates)) &
                              (pl.col('last_close') >= 5) & ~pl.col('symbol').is_in(load_etfs()))
    metadata = pl.read_csv(UNI/'universe_stage1.csv', columns=['symbol','name','exchange','status'])
    # Keep listed equity classes, including ADRs and REITs. Status is descriptive only.
    exclude = r'(?i)\b(ETF|ETN|warrants?|units?|rights|preferred|fund|debentures?|notes)\b'
    shares = (eligible.join(metadata, on='symbol', validate='1:1')
              .filter(~pl.col('name').str.contains(exclude))
              .sort(['median_dollar_volume','symbol'], descending=[True,False]))
    selected = shares.head(SIZE).with_row_index('liquidity_rank', offset=1)
    names = sorted(selected['symbol'])
    wide = (bars.filter(pl.col('symbol').is_in(names))
            .pivot(on='symbol', index='date', values='c').sort('date'))
    assert wide['date'].equals(dates) and len(names) == SIZE
    panel = pd.DataFrame(wide.select(names).to_numpy(), columns=names,
                         index=pd.Index(dates.to_list(), name='date'))
    assert np.isfinite(panel.values).all() and (panel.values > 0).all()
    universe = pd.DataFrame(selected.to_dicts()).set_index('symbol')
    print('Basic filters, name screen, panel:', len(eligible), len(shares), panel.shape)
    return panel, universe, dict(basic=len(eligible), name_screen=len(shares))


def unit_roots(log_prices):
    """An I(1) diagnostic, not proof. Keep the original family of tests intact."""
    rows = []
    for symbol, y in log_prices.items():
        level = adfuller(y, regression='c', maxlag=MAX_LAG, autolag='BIC', result_object=False)
        diff = adfuller(np.diff(y), regression='c', maxlag=MAX_LAG, autolag='BIC', result_object=False)
        rows.append((symbol, level[1], diff[1], level[1] >= ALPHA and diff[1] < ALPHA))
    return pd.DataFrame(rows, columns=['symbol','level_adf_p','diff_adf_p','i1_ok']).set_index('symbol')


def rank_pairs(panel, logs, diagnostic):
    # pdist and triu_indices both enumerate the upper triangle in row-major order.
    names = panel.columns.to_numpy()
    i, j = np.triu_indices(len(names), 1)
    normalized = panel.values / panel.values[0]
    pairs = pd.DataFrame({'y': names[i], 'x': names[j],
                          'ssd': pdist(normalized.T, metric='sqeuclidean')})
    pairs['distance_rank'] = pairs.ssd.rank(method='first').astype(int)

    # log(y) = intercept + beta * log(x) + residual. The dependent ticker sorts first.
    logp = np.ascontiguousarray(logs.values.T)
    means = logp.mean(axis=1)
    centered = logp - means[:, None]
    cross = centered @ centered.T
    beta = cross[i,j] / cross[j,j]
    pairs['intercept'] = means[i] - beta * means[j]
    pairs['beta'] = beta
    tests = [coint(logp[a], logp[b], trend='c', maxlag=MAX_LAG, autolag='BIC')[:2]
             for a, b in zip(i,j)]
    assert np.isfinite(tests).all()
    pairs[['eg_stat','p_raw']] = np.array(tests)
    pairs['eg_rank'] = pairs.eg_stat.rank(method='first').astype(int)
    reject, adjusted, _, _ = multipletests(pairs.p_raw, alpha=ALPHA, method='holm')
    pairs['p_holm'] = adjusted
    pairs['holm_reject'] = reject
    ok = diagnostic.loc[names,'i1_ok'].to_numpy()
    pairs['both_i1'] = ok[i] & ok[j]
    pairs['confirmed'] = reject & pairs.both_i1
    return pairs


def compare(pairs):
    rows = []
    for k in sorted({5, 10, TOP, 50, 100}):
        n = int(((pairs.distance_rank <= k) & (pairs.eg_rank <= k)).sum())
        rows.append(dict(k=k, shared=n, overlap=n/k, jaccard=n/(2*k-n)))
    return pd.DataFrame(rows)


def main():
    start = time.perf_counter()
    OUT.mkdir(exist_ok=True)
    panel, universe, counts = load_panel()
    logs = np.log(panel)
    diagnostics = unit_roots(logs)
    universe = universe.join(diagnostics)
    panel.to_csv(OUT/'daily_close.csv')
    universe.to_csv(OUT/'universe.csv')
    pairs = rank_pairs(panel, logs, diagnostics)
    distance = pairs.sort_values('distance_rank')
    eg = pairs.sort_values('eg_rank')
    distance[['distance_rank','y','x','ssd','eg_rank','p_raw','p_holm','both_i1','confirmed']].to_csv(
        OUT/'distance.csv', index=False)
    eg.to_csv(OUT/'cointegration.csv', index=False)
    eg[eg.confirmed].to_csv(OUT/'confirmed.csv', index=False)
    both = pairs[(pairs.distance_rank <= TOP) | (pairs.eg_rank <= TOP)].copy()
    both['list'] = np.select([both.distance_rank > TOP, both.eg_rank > TOP],
                             ['EG only', 'SSD only'], default='both')
    both.sort_values(['list','distance_rank','eg_rank']).to_csv(OUT/'top20_comparison.csv', index=False)
    # Repeat the ranking comparison on pairs with two plausible I(1) series.
    # Never refit or change the Holm family after inspecting the diagnostics.
    subset = pairs.loc[pairs.both_i1].copy()
    for rank in ('distance_rank', 'eg_rank'):
        subset[rank] = subset[rank].rank().astype(int)
    subset.sort_values('eg_rank').head(TOP).to_csv(OUT/'i1_eg_top20.csv', index=False)
    compare(subset).to_csv(OUT/'i1_overlap.csv', index=False)
    overlaps = compare(pairs)
    overlaps.to_csv(OUT/'overlap.csv', index=False)
    summary = dict(start=str(panel.index[0]), end=str(panel.index[-1]), sessions=len(panel),
                   **counts, stocks=SIZE, liquidity_cutoff=float(universe.median_dollar_volume.min()),
                   i1_ok=int(diagnostics.i1_ok.sum()), pairs=len(pairs),
                   both_i1=int(pairs.both_i1.sum()), raw_5pct=int((pairs.p_raw < ALPHA).sum()),
                   raw_i1_5pct=int((subset.p_raw < ALPHA).sum()),
                   i1_rank_spearman=float(subset.distance_rank.corr(subset.eg_rank)),
                   holm_5pct=int(pairs.holm_reject.sum()), confirmed=int(pairs.confirmed.sum()),
                   confirmed_in_distance20=int(distance.head(TOP).confirmed.sum()),
                   rank_spearman=float(pairs.distance_rank.corr(pairs.eg_rank)),
                   alpha=ALPHA, max_lag=MAX_LAG, autolag='BIC', top=TOP,
                   versions={p:version(p) for p in ['numpy','pandas','polars','scipy','statsmodels']})
    (OUT/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(summary, '\n', overlaps, '\nElapsed seconds:', round(time.perf_counter()-start, 1))


if __name__ == '__main__':
    main()
