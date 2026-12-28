"""Recompute the main table from published pair records without market data."""
from pathlib import Path
import pandas as pd
from rolling.convergence import totals, DIMS

folder = Path(__file__).resolve().parent / 'results/final'
pairs = pd.read_csv(folder / 'pairs.csv.gz')
shared = pairs[pairs.matched & (pairs['sample'] == 'rank')]
actual = totals(shared, ['horizon'] + DIMS)
expected = pd.read_csv(folder / 'matched.csv')
pd.testing.assert_frame_equal(actual, expected, rtol=1e-10, atol=1e-12)
assert len(actual) == 48 and shared.cutoff.nunique() == 19
print('Verified 48 groups across 19 common cutoffs')
