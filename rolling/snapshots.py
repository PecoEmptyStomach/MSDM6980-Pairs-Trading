"""Build a local, dated label file from git objects, never run downloaded code."""
from pathlib import Path
from subprocess import check_output
from io import BytesIO
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'Data/industry'


def git(*args):
    return check_output(['git', '--git-dir='+str(ROOT/'tmp/sp-industry.git'), *args])


if __name__=='__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    history = git('log','--format=%cI %H','--','sp500.csv').decode().splitlines()
    labels = []
    for line in history:
        stamp, rev = line.split()
        date = pd.Timestamp(stamp).tz_convert('America/New_York').date().isoformat()
        if not '2020-04-01' <= date <= '2026-09-21':
            continue
        df = pd.read_csv(BytesIO(git('show',rev+':sp500.csv')),dtype=str)
        df = df.rename(columns={'GICS Sub Industry':'GICS Sub-Industry'})
        df = df[['Symbol','Security','GICS Sector','GICS Sub-Industry','CIK']].copy()
        df.columns=['symbol','company','sector','industry','cik']
        df['symbol']=df.symbol.str.strip().str.upper().str.replace('-','.',regex=False)
        df['industry']=df.industry.str.strip().str.replace(r'\s+',' ',regex=True)
        df['published']=date
        df['revision']=rev
        print(date,len(df),df.industry.nunique(),df.symbol.duplicated().sum(),df.isna().sum().sum())
        assert df.symbol.is_unique and df.industry.notna().all() and len(df)>=490
        labels.append(df)
    pd.concat(labels).drop_duplicates(['published','symbol']).sort_values(['published','symbol']).to_csv(
        OUT/'historical_labels.csv',index=False)
    (OUT/'LICENSE.txt').write_bytes(git('show','HEAD:LICENSE'))
