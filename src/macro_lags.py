"""DESIGN_V6_SLV1 §3.1 -- engine-side macro loading with release-availability lags (config-driven).

The engine only ever sees macro values that were publicly available at decision time: FRED daily
series (yield_curve, credit_spread) carry a +1 trading-day publication delay; the weekly
financial-stress index (STLFSI4, forward-filled to daily) carries +5 trading days (release ~1 week
after week-end). VIX is same-day market data (0). Lags are applied ON TOP of the standard 1-td obs
lag downstream (§4.4). Known-answer unit test: scripts/test_regime_engines.py / run_tests.py."""
import pandas as pd
from .config import MACRO_ENGINE_SOURCE, MACRO_ENGINE_COLS, MACRO_RELEASE_LAGS


def apply_release_lags(macro_df, lags=None):
    """Shift each column by its release lag (trading days) on the frame's own (trading-day) index."""
    lags = MACRO_RELEASE_LAGS if lags is None else lags
    out = macro_df.copy()
    for c in out.columns:
        k = int(lags.get(c, 0))
        if k:
            out[c] = out[c].shift(k)
    return out


def load_engine_macro(daily_grid, cols=None, path=None, lags=None):
    """Load the engine-side macro, apply release lags on the source (trading-day) grid, then reindex
    to `daily_grid`. Returns a DataFrame with `cols` columns (release-lagged)."""
    cols = MACRO_ENGINE_COLS if cols is None else cols
    path = MACRO_ENGINE_SOURCE if path is None else path
    m = pd.read_csv(path, index_col=0, parse_dates=True)
    m = apply_release_lags(m, lags)
    return m[cols].reindex(daily_grid)
