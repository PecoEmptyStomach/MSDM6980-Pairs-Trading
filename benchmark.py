"""Synthetic timing only. No project prices, pair selection, or hypothesis results."""
import time
from importlib.metadata import version
import numpy as np
from scipy.spatial.distance import pdist
from statsmodels.tsa.stattools import coint

rng = np.random.default_rng(6980)
print({p: version(p) for p in ('polars','numpy','scipy','statsmodels')})
for length, count, reps in [(251,200,500),(97000,20,6)]:
    series = rng.normal(size=(count,length)).cumsum(axis=1)
    start = time.perf_counter()
    pdist(series, metric='sqeuclidean')
    elapsed = time.perf_counter()-start
    print('T', length, 'SSD projected seconds/19900', elapsed*19900/(count*(count-1)/2))
    times = []
    for i in range(reps+1):
        start = time.perf_counter()
        coint(series[i%count], series[(i+1)%count], trend='c', maxlag=5, autolag='bic')
        times.append(time.perf_counter()-start)
    print('EG median seconds/test', np.median(times[1:]), 'projected seconds/19900', np.mean(times[1:])*19900)
