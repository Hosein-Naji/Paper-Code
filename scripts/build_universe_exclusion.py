"""Phase 1 / D1 -- quantify the data-availability exclusion of the frozen universe.

Best-effort, web-reconstructed (see REVISION_PLAN.md Phase 1). The frozen file
`sp100_adjusted_close_2005_2025.xlsx` is the POST-exclusion universe (112 names).
This script reconstructs the dropped tail (former S&P 100 mega-caps that delisted
2005-2025 and therefore have no yfinance price series) and writes two CSV artifacts.
"""
import os, sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT  = os.path.join(ROOT, 'outputs')


def atomic_csv(df, path, **kw):
    tmp = path + '.tmp'
    df.to_csv(tmp, **kw)
    os.replace(tmp, path)


def main():
    # ---- The frozen file universe (post-exclusion) ----
    prices = pd.read_excel(os.path.join(ROOT, 'sp100_adjusted_close_2005_2025.xlsx'),
                           index_col=0, parse_dates=True)
    file112 = sorted(prices.columns.tolist())
    file_set = set(file112)
    assert len(file112) == 112, f'expected 112 names, got {len(file112)}'

    # ---- Current S&P 100 (^OEX), from Wikipedia (fetched 2026-06) ----
    current_oex = sorted(set(
        'AAPL,ABBV,ABT,ACN,ADBE,AMAT,AMD,AMGN,AMT,AMZN,AVGO,AXP,BA,BAC,BKNG,BLK,BMY,BNY,BRK-B,C,CAT,CL,'
        'CMCSA,COF,COP,COST,CRM,CSCO,CVS,CVX,DE,DHR,DIS,DUK,EMR,FDX,GD,GE,GEV,GILD,GM,GOOG,GOOGL,GS,HD,HON,'
        'IBM,INTC,INTU,ISRG,JNJ,JPM,KO,LIN,LLY,LMT,LOW,LRCX,MA,MCD,MDLZ,MDT,META,MMM,MO,MRK,MS,MSFT,MU,NEE,'
        'NFLX,NKE,NOW,NVDA,ORCL,PEP,PFE,PG,PLTR,PM,QCOM,RTX,SBUX,SCHW,SO,SPG,T,TMO,TMUS,TSLA,TXN,UBER,UNH,'
        'UNP,UPS,USB,V,VZ,WFC,WMT,XOM'.split(',')))

    # ---- Best-effort curated DEAD-TICKER tail: former S&P 100 (^OEX) mega-caps that
    #      DELISTED 2005-2025 and therefore carry no yfinance price series (the
    #      availability-exclusion mechanism). reason_bucket in {zero_go, distressed, benign}.
    #      conf = confidence that the name was specifically in ^OEX (not merely ^GSPC). ----
    dropped = [
        # ticker, company, year, reason_detail, reason_bucket, conf
        ('LEH',  'Lehman Brothers',             2008, 'Chapter 11 bankruptcy',                              'zero_go',    'high'),
        ('WM',   'Washington Mutual',           2008, 'Bank failure / bankruptcy',                          'zero_go',    'med'),
        ('FNM',  'Fannie Mae',                  2008, 'Federal conservatorship; NYSE delist 2010',          'zero_go',    'high'),
        ('FRE',  'Freddie Mac',                 2008, 'Federal conservatorship; NYSE delist 2010',          'zero_go',    'high'),
        ('GMGMQ','General Motors (old)',        2009, 'Ch.11 bankruptcy; pre-2009 series lost (new GM relisted 2010, in file)','zero_go','high'),
        ('BSC',  'Bear Stearns',                2008, 'Distressed fire-sale to JPMorgan',                   'distressed', 'high'),
        ('MER',  'Merrill Lynch',               2009, 'Distressed acquisition by Bank of America',          'distressed', 'high'),
        ('WB',   'Wachovia',                    2008, 'Distressed acquisition by Wells Fargo',              'distressed', 'high'),
        ('BUD',  'Anheuser-Busch',              2008, 'Acquired by InBev',                                  'benign',     'high'),
        ('WYE',  'Wyeth',                       2009, 'Acquired by Pfizer',                                 'benign',     'high'),
        ('SGP',  'Schering-Plough',             2009, 'Acquired by Merck',                                  'benign',     'high'),
        ('DNA',  'Genentech',                   2009, 'Acquired by Roche',                                  'benign',     'high'),
        ('G',    'Gillette',                    2005, 'Acquired by Procter & Gamble',                       'benign',     'high'),
        ('BNI',  'Burlington Northern Santa Fe',2010, 'Acquired by Berkshire Hathaway',                     'benign',     'med'),
        ('NSM',  'National Semiconductor',      2011, 'Acquired by Texas Instruments',                      'benign',     'low'),
        ('MOT',  'Motorola',                    2011, 'Split (MSI / Motorola Mobility -> Google)',          'benign',     'med'),
        ('SLE',  'Sara Lee',                    2012, 'Split / restructuring',                              'benign',     'low'),
        ('HNZ',  'H.J. Heinz',                  2013, 'Taken private (3G/Berkshire); -> Kraft Heinz 2015',  'benign',     'med'),
        ('DELL', 'Dell (old)',                  2013, 'Went private (relisted 2018 as DELL)',               'benign',     'high'),
        ('TYC',  'Tyco International',           2016, 'Merged with Johnson Controls',                       'benign',     'high'),
        ('EMC',  'EMC Corp',                    2016, 'Acquired by Dell',                                   'benign',     'high'),
        ('MON',  'Monsanto',                    2018, 'Acquired by Bayer',                                  'benign',     'high'),
        ('TWX',  'Time Warner',                 2018, 'Acquired by AT&T',                                   'benign',     'high'),
        ('APC',  'Anadarko Petroleum',          2019, 'Acquired by Occidental',                             'benign',     'med'),
        ('CELG', 'Celgene',                     2019, 'Acquired by Bristol-Myers Squibb',                   'benign',     'high'),
        ('AGN',  'Allergan',                    2020, 'Acquired by AbbVie',                                 'benign',     'high'),
        ('RTN',  'Raytheon',                    2020, 'Merged with United Technologies -> RTX',             'benign',     'high'),
        ('UTX',  'United Technologies',         2020, 'Merged -> RTX / Carrier / Otis',                     'benign',     'high'),
        ('AVP',  'Avon Products',               2020, 'Acquired by Natura',                                 'benign',     'med'),
        ('S',    'Sprint',                      2020, 'Merged into T-Mobile US',                            'benign',     'med'),
    ]
    dd = pd.DataFrame(dropped, columns=['ticker', 'company', 'event_year',
                                        'reason_detail', 'reason_bucket', 'oex_confidence'])
    dd['in_file'] = dd['ticker'].isin(file_set)

    # sanity: none of the curated dead tickers should be present in the 112-name file
    leaked = dd[dd['in_file']]
    assert leaked.empty, f'curated dropped ticker(s) present in file: {leaked.ticker.tolist()}'

    n_drop = len(dd)
    n_pre = 112 + n_drop

    print('=' * 70)
    print('D1 -- UNIVERSE EXCLUSION (best-effort, web-reconstructed)')
    print('=' * 70)
    print(f'Kept (frozen file universe)        : 112')
    print(f'Reconstructed dropped dead-tickers : {n_drop}')
    print(f'=> estimated pre-exclusion union   : {n_pre}  (lower bound; curated)')
    print(f'Dropped as share of pre-exclusion  : {n_drop / n_pre:.1%}')
    print()
    print('By reason bucket:')
    print(dd['reason_bucket'].value_counts().to_string())
    print()
    zg = dd[dd.reason_bucket.isin(['zero_go', 'distressed'])]['ticker'].tolist()
    print(f'Zero-go / distressed (the upward-bias tail, n={len(zg)}):')
    print(' ', zg)
    print()
    print(dd[['ticker', 'company', 'event_year', 'reason_bucket', 'oex_confidence']].to_string(index=False))

    # ---- Exact (verifiable) current-vs-file turnover diff ----
    cur_absent = sorted(set(current_oex) - file_set)
    file_legacy = sorted(file_set - set(current_oex))
    print()
    print('Current ^OEX members ABSENT from file (mostly outside author PIT snapshot; data exists):')
    print(' ', cur_absent)
    print('File names no longer in ^OEX (legacy members PRESERVED with data):')
    print(' ', file_legacy)

    # ---- Save artifacts atomically ----
    atomic_csv(dd, os.path.join(OUT, 'universe_exclusion_table.csv'), index=False)
    summary = pd.DataFrame({
        'metric': ['kept_file_universe', 'dropped_dead_tickers_reconstructed',
                   'estimated_pre_exclusion_union', 'dropped_share', 'zero_go',
                   'distressed', 'benign_acquisition', 'current_oex_absent_from_file',
                   'file_legacy_members_preserved'],
        'value': [112, n_drop, n_pre, round(n_drop / n_pre, 4),
                  int((dd.reason_bucket == 'zero_go').sum()),
                  int((dd.reason_bucket == 'distressed').sum()),
                  int((dd.reason_bucket == 'benign').sum()), len(cur_absent), len(file_legacy)]
    })
    atomic_csv(summary, os.path.join(OUT, 'universe_exclusion_summary.csv'), index=False)
    print()
    print(f'Saved -> outputs/universe_exclusion_table.csv  ({len(dd)} rows)')
    print(f'Saved -> outputs/universe_exclusion_summary.csv')


if __name__ == '__main__':
    main()
