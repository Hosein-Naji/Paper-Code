#!/usr/bin/env python
"""Sleeve definability check (operator/analyze-chat request 2026-07-08): partition the frozen 112
names into stable sleeves for the candidate 'sleeve' vehicle. STATIC GICS classification (mega-caps
whose sector membership is stable over 2005-2026). This is a FEASIBILITY artifact -- the map is
hand-curated and APPROXIMATE (a handful of names have GICS reclassification history, flagged); it
should be validated against an official GICS/yfinance source before the sleeve arm is finalized.

Writes outputs/audit_2026-07-08/sleeve_map.csv and prints sleeve sizes for the 11-GICS grouping and
a defensive/cyclical binary."""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'outputs', 'audit_2026-07-08')
os.makedirs(OUT, exist_ok=True)

# GICS sector per ticker (static; caveats: V/MA/PYPL are payment/fintech names with GICS history
# between IT and Financials -- classified per their long-run GICS home; UBER -> Industrials
# (Passenger Ground Transportation); GOOG/GOOGL/META/NFLX/DIS/CHTR/CMCSA -> Communication Services
# post-2018 GICS).
SECTOR = {
 'AAPL':'Information Technology','ACN':'Information Technology','ADBE':'Information Technology',
 'AMD':'Information Technology','AVGO':'Information Technology','CRM':'Information Technology',
 'CSCO':'Information Technology','IBM':'Information Technology','INTC':'Information Technology',
 'INTU':'Information Technology','MA':'Information Technology','MSFT':'Information Technology',
 'NOW':'Information Technology','NVDA':'Information Technology','ORCL':'Information Technology',
 'PLTR':'Information Technology','QCOM':'Information Technology','TXN':'Information Technology',
 'V':'Information Technology','XRX':'Information Technology',
 'ABBV':'Health Care','ABT':'Health Care','AMGN':'Health Care','BAX':'Health Care',
 'BIIB':'Health Care','BMY':'Health Care','CVS':'Health Care','DHR':'Health Care',
 'GILD':'Health Care','ISRG':'Health Care','JNJ':'Health Care','LLY':'Health Care',
 'MDT':'Health Care','MRK':'Health Care','PFE':'Health Care','TMO':'Health Care','UNH':'Health Care',
 'AIG':'Financials','AXP':'Financials','BAC':'Financials','BK':'Financials','BLK':'Financials',
 'BRK-B':'Financials','C':'Financials','COF':'Financials','GS':'Financials','JPM':'Financials',
 'MET':'Financials','MS':'Financials','PYPL':'Financials','SCHW':'Financials','USB':'Financials',
 'WFC':'Financials',
 'AMZN':'Consumer Discretionary','BKNG':'Consumer Discretionary','EBAY':'Consumer Discretionary',
 'F':'Consumer Discretionary','GM':'Consumer Discretionary','LOW':'Consumer Discretionary',
 'MCD':'Consumer Discretionary','NKE':'Consumer Discretionary','SBUX':'Consumer Discretionary',
 'TGT':'Consumer Discretionary','TSLA':'Consumer Discretionary',
 'CL':'Consumer Staples','COST':'Consumer Staples','KHC':'Consumer Staples','KO':'Consumer Staples',
 'MDLZ':'Consumer Staples','MO':'Consumer Staples','PEP':'Consumer Staples','PG':'Consumer Staples',
 'PM':'Consumer Staples','WMT':'Consumer Staples',
 'BA':'Industrials','CAT':'Industrials','EMR':'Industrials','FDX':'Industrials','GD':'Industrials',
 'GE':'Industrials','HON':'Industrials','LMT':'Industrials','MMM':'Industrials','RTX':'Industrials',
 'UBER':'Industrials','UNP':'Industrials','UPS':'Industrials',
 'CHTR':'Communication Services','CMCSA':'Communication Services','DIS':'Communication Services',
 'GOOG':'Communication Services','GOOGL':'Communication Services','META':'Communication Services',
 'NFLX':'Communication Services','T':'Communication Services','TMUS':'Communication Services',
 'VZ':'Communication Services',
 'COP':'Energy','CVX':'Energy','XOM':'Energy',
 'AEP':'Utilities','DUK':'Utilities','ETR':'Utilities','NEE':'Utilities','SO':'Utilities',
 'AA':'Materials','DD':'Materials','DOW':'Materials','LIN':'Materials',
 'AMT':'Real Estate','SPG':'Real Estate','WY':'Real Estate',
}

# defensive/cyclical binary (standard low-beta grouping): Staples + Health Care + Utilities +
# traditional telecom carriers are DEFENSIVE; everything else CYCLICAL.
DEFENSIVE_SECTORS = {'Consumer Staples', 'Health Care', 'Utilities'}
TELECOM_DEFENSIVE = {'T', 'VZ', 'TMUS'}


def defcyc(tk):
    if SECTOR[tk] in DEFENSIVE_SECTORS or tk in TELECOM_DEFENSIVE:
        return 'Defensive'
    return 'Cyclical'


def main():
    lr = pd.read_parquet(os.path.join(ROOT, 'log_returns.parquet'))
    tickers = sorted(lr.columns)
    missing = [t for t in tickers if t not in SECTOR]
    assert not missing, f'unmapped tickers: {missing}'
    df = pd.DataFrame({'ticker': tickers})
    df['gics_sector'] = df['ticker'].map(SECTOR)
    df['def_cyc'] = df['ticker'].map(defcyc)
    tmp = os.path.join(OUT, 'sleeve_map.csv'); df.to_csv(tmp + '.tmp', index=False)
    os.replace(tmp + '.tmp', tmp)

    print(f'{len(tickers)} names mapped, 0 unmapped.')
    print('\n11-GICS sleeve sizes:')
    print(df['gics_sector'].value_counts().to_string())
    print(f"\nthin sleeves (<=5 names): "
          f"{df['gics_sector'].value_counts()[lambda s: s<=5].to_dict()}")
    print('\ndefensive/cyclical binary sizes:')
    print(df['def_cyc'].value_counts().to_string())
    print(f'\nsaved -> {tmp}')


if __name__ == '__main__':
    main()
