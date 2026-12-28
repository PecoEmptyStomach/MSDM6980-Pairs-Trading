"""Phase 1. Run from MSDM6980 with the parent virtual environment."""
from pathlib import Path, PurePosixPath
import io
import json
import shutil
import stat
import time
import zipfile
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent
ZIP = ROOT / 'Data/alpaca-pairs-funnel.zip'
DATA = ZIP.parent / 'alpaca-pairs-funnel'
OUT = ROOT / 'reports'


def prepare(z):
    files = z.infolist()
    assert len({f.filename.casefold() for f in files}) == len(files)
    chosen = []
    for f in files:
        path = PurePosixPath(f.filename)
        if (path.parts[0] != DATA.name or '..' in path.parts or '\\' in f.filename
                or stat.S_ISLNK(f.external_attr >> 16) or f.flag_bits & 1):
            raise ValueError(f.filename)
        if ((path.parent.name == 'stage1_daily' and path.suffix == '.parquet')
            or (path.parent.name == 'universe' and path.suffix in {'.csv', '.json', '.txt'})
            or path.relative_to(DATA.name).as_posix() in {'README.md','config.json','logs/qa_report.json'}):
            chosen.append(f)
    size = sum(f.file_size for f in chosen)
    total = sum(f.file_size for f in files)
    print('ZIP entries, bytes packed/unpacked, selected files/bytes:', len(files),
          ZIP.stat().st_size, total, len(chosen), size)
    if shutil.disk_usage(ZIP.parent).free < size:
        raise OSError('Insufficient free space')
    for f in chosen:
        dst = ZIP.parent / f.filename
        if not dst.resolve().is_relative_to(ZIP.parent.resolve()):
            raise ValueError(dst)
        if dst.exists():
            if dst.stat().st_size != f.file_size:
                raise ValueError(dst)
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        temp = dst.with_suffix(dst.suffix + '.part')
        with z.open(f) as src, temp.open('xb') as out:
            shutil.copyfileobj(src, out, 2**20)  # reading to EOF verifies CRC
        temp.rename(dst)


def quality(df):
    o, h, l, c, v = map(pl.col, 'ohlcv')
    return df.select(
        pl.sum_horizontal(pl.all().null_count().cast(pl.Int64)).alias('nulls'),
        pl.sum_horizontal(pl.col(pl.Float64).is_finite().not_().sum()).alias('nonfinite'),
        ((h < pl.max_horizontal(o, c, l)) | (l > pl.min_horizontal(o, c, h))).sum().alias('bad_ohlc'),
        (l <= 0).sum().alias('nonpositive_low'), (c <= 0).sum().alias('nonpositive_close'),
        (v <= 0).sum().alias('nonpositive_volume'), (pl.col('n') <= 0).sum().alias('nonpositive_count')
    ).row(0, named=True)


def minutes(z):
    # Session boundaries from the supplied exchange calendar, including early closes.
    cal = pl.read_csv(DATA / 'universe/calendar.csv')
    epoch = np.datetime64('1970-01-01')
    days = (cal['date'].to_numpy().astype('datetime64[D]') - epoch).astype(int)
    zone = ZoneInfo('America/New_York')
    def boundary(field):
        return np.array([int(datetime.fromisoformat(r['date']+'T'+r[field])
                         .replace(tzinfo=zone).timestamp() * 1000) for r in cal.to_dicts()])
    start, stop = boundary('open'), boundary('close')
    index = np.full(days[-1]+1, -1)
    index[days] = np.arange(len(days))
    expected = (stop-start)//60000
    files = [f for f in z.infolist() if '/stage2_minute/' in f.filename and f.filename.endswith('.parquet')]
    report = OUT / 'minute_audit.csv'
    if report.exists():
        prev = pl.read_csv(report)
        if dict(prev.select('symbol','crc').iter_rows()) == {Path(f.filename).stem:f.CRC for f in files}:
            print('Reusing minute audit')
            return
    rows = []
    tick = time.perf_counter()
    for f in files:
        sym = Path(f.filename).stem
        df = pl.read_parquet(io.BytesIO(z.read(f)))
        assert df['symbol'].min() == df['symbol'].max() == sym
        d = df['date'].cast(pl.Int32).to_numpy()
        assert d.min() >= 0 and d.max() < len(index)
        idx = index[d]
        assert idx.min() >= 0
        t = df['t'].dt.timestamp('ms').to_numpy()
        dt = np.diff(t)
        counts = np.bincount(idx, minlength=len(days))
        active = counts > 0
        late = t >= stop[idx]
        early = t < start[idx]
        rows.append(dict(symbol=sym, crc=f.CRC, rows=len(t), sessions=int(active.sum()),
                         first=str(df['date'].min()), last=str(df['date'].max()),
                         duplicates=int(len(t)-len(np.unique(t)) if (dt<0).any() else (dt==0).sum()),
                         unsorted=int((dt<0).sum()), off_grid=int((t%60000!=0).sum()),
                         preopen=int(early.sum()), postclose=int(late.sum()),
                         regular_day_full=int(((counts==390)&(expected==390)).sum()),
                         scheduled=int(expected[active].sum()),
                         recent_rows=int(counts[-252:].sum()), **quality(df)))
        if len(rows)%200==0:
            print(len(rows), 'minute files in', round(time.perf_counter()-tick,1), 's', flush=True)
    pl.DataFrame(rows).sort('symbol').write_csv(report)


def summarize_minutes():
    m = pl.read_csv(OUT / 'minute_audit.csv')
    top = pl.read_csv(DATA / 'universe/selected_top1000.csv')
    assert m.height == m['symbol'].n_unique() and set(m['symbol']) == set(top['symbol'])
    totals = m.drop('crc', 'symbol', 'first', 'last', 'recent_rows').sum().row(0, named=True)
    totals.update(symbols=m.height, start=m['first'].min(), end=m['last'].max(),
                  mean_bars=totals['rows']/totals['sessions'],
                  full_390_share=totals['regular_day_full']/totals['sessions'],
                  scheduled_coverage=(totals['rows']-totals['preopen']-totals['postclose'])/totals['scheduled'])
    (OUT / 'minute_summary.json').write_text(json.dumps(totals, indent=2)+'\n')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    with zipfile.ZipFile(ZIP) as archive:
        prepare(archive)
        minutes(archive)
    summarize_minutes()
