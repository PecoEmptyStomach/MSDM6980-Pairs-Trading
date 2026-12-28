"""Cross-check saved results without reading the raw ZIP or refitting every test."""
from itertools import combinations
import json
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.adfvalues import mackinnonp

from select_pairs import OUT, UNI, TOP, MAX_LAG, ALPHA, END, START_EXCLUSIVE


def read(name):
    return pd.read_csv(OUT / name, float_precision='round_trip')


def main():
    prices = read('daily_close.csv').set_index('date')
    universe = read('universe.csv').set_index('symbol')
    cal = pd.read_csv(UNI / 'calendar.csv').date
    expected = cal[(cal > str(START_EXCLUSIVE)) & (cal <= str(END))]
    assert list(prices.index) == list(expected)
    assert list(prices.columns) == sorted(universe.index)
    assert (prices > 0).all().all() and (universe.valid_days == len(expected)).all()
    assert universe.median_dollar_volume.is_monotonic_decreasing

    d, e = read('distance.csv'), read('cointegration.csv')
    keys = ['y','x']
    assert list(zip(*[e.sort_values(keys)[k] for k in keys])) == list(combinations(prices.columns, 2))
    assert d.ssd.is_monotonic_increasing and e.eg_stat.is_monotonic_increasing
    assert d.distance_rank.tolist() == e.eg_rank.tolist() == list(range(1,len(e)+1))
    pd.testing.assert_frame_equal(d, e.sort_values('distance_rank')[d.columns].reset_index(drop=True))
    # Direct sums over ticks instead of scipy's condensed distance vector.
    norm = {s: x.to_numpy()/x.iloc[0] for s, x in prices.items()}
    ssd = [np.sum((norm[a]-norm[b])**2) for a,b in zip(d.y,d.x)]
    np.testing.assert_allclose(d.ssd, ssd, rtol=1e-11)
    # The two branches of the MacKinnon approximation meet near -2.62.
    # Sort by raw p for Holm, independently of the statistic-based EG ranking.
    order = np.argsort(e.p_raw.to_numpy())
    adjusted = np.empty(len(e))
    adjusted[order] = np.maximum.accumulate(e.p_raw.to_numpy()[order]*np.arange(len(e),0,-1)).clip(max=1)
    np.testing.assert_allclose(e.p_holm, adjusted)
    assert np.array_equal(e.holm_reject, adjusted <= ALPHA)
    assert np.array_equal(e.both_i1, e.y.map(universe.i1_ok) & e.x.map(universe.i1_ok))
    assert np.array_equal(e.confirmed, e.holm_reject & e.both_i1)
    pd.testing.assert_frame_equal(read('confirmed.csv'), e[e.confirmed].reset_index(drop=True),
                                  check_dtype=False)

    # Re-derive both OLS coefficients and the residual ADF statistic on either top list.
    sample = e[(e.eg_rank <= TOP) | (e.distance_rank <= TOP)]
    for row in sample.itertuples():
        y, x = np.log(prices[[row.y, row.x]].values.T)
        design = np.column_stack([np.ones(len(x)),x])
        params = np.linalg.lstsq(design,y,rcond=None)[0]
        stat = adfuller(y-design@params, regression='n', maxlag=MAX_LAG,
                        autolag='BIC', result_object=False)[0]
        p = mackinnonp(stat, regression='c', N=2)
        np.testing.assert_allclose([*params,stat,p],
                                   [row.intercept,row.beta,row.eg_stat,row.p_raw], atol=1e-10,rtol=1e-9)
    for frame, name in [(e,'overlap.csv'), (e[e.both_i1],'i1_overlap.csv')]:
        for r in read(name).itertuples():
            a, b = set(frame.nsmallest(r.k,'ssd').index), set(frame.head(r.k).index)
            assert len(a & b) == r.shared
            np.testing.assert_allclose([r.overlap,r.jaccard],[len(a&b)/r.k,len(a&b)/len(a|b)])
    result = dict(days=len(prices), stocks=len(universe), all_ssd_and_holm=len(e),
                  eg_manual_checks=len(sample), verified=True)
    (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)


if __name__ == '__main__':
    main()
