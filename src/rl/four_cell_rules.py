"""Named C0/C1 wrappers around the existing volatility-targeting mathematics."""
from ..baselines import regime_voltarget_soft, vol_target_leverage
from .four_cell_config import FREEZE
from .sleeve_rules import run_sleeve_rule, sleeve_calibration


def evaluate_C0(panel, period="confirmatory"):
    """C0: causal rolling volatility targeting, with no explicit regime input."""
    c = sleeve_calibration(panel)
    hi = float(FREEZE["conventional"]["leverage_max"])
    fn = lambda p, i: vol_target_leverage(float(p["book_vol21"][i]), c["sigma_star"], hi=hi)
    out = run_sleeve_rule(panel, fn, period=period, regime_variant="none", decision_freq="weekly",
                          episode_length_weeks=10 ** 9)
    out["cell"] = "C0"; out["rule"] = "VolTarget"
    return out


def evaluate_C1(panel, period="confirmatory"):
    """C1: the same strategy with its scalar volatility forecast conditioned on the posterior."""
    c = sleeve_calibration(panel)
    hi = float(FREEZE["conventional"]["leverage_max"])
    fn = lambda p, i: regime_voltarget_soft(p["slv1_soft_fc"][i], c["vol_table"],
                                            c["sigma_star"], hi=hi)
    out = run_sleeve_rule(panel, fn, period=period, regime_variant="none", decision_freq="weekly",
                          episode_length_weeks=10 ** 9)
    out["cell"] = "C1"; out["rule"] = "SoftRegimeVolTarget"
    out["posterior_source"] = "slv1_soft_fc"
    return out


def evaluate_conventional_cells(panel, period="confirmatory"):
    return {"C0": evaluate_C0(panel, period), "C1": evaluate_C1(panel, period)}

