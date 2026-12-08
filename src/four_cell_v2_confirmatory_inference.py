"""Generation-3 confirmatory contrasts with one shared seed/time bootstrap.

H1-H3 are the fixed primary family. H4 is emitted only as a prespecified secondary,
descriptive contrast because R1 uses current+h8 while C1 uses causal h1.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "config" / "four_cell_v2_confirmatory_protocol.yaml"
PRIMARY_HYPOTHESES = ("H1", "H2", "H3")
SECONDARY_HYPOTHESES = ("H4",)
ALL_HYPOTHESES = PRIMARY_HYPOTHESES + SECONDARY_HYPOTHESES


def load_protocol(path=PROTOCOL_PATH):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if cfg.get("protocol_id") != "four_cell_v2_generation3_confirmatory":
        raise ValueError("unexpected Generation-3 confirmatory protocol")
    if cfg.get("evaluation_window_status") != "sealed_unopened":
        raise ValueError("evaluation window is not sealed")
    if tuple(cfg["multiplicity"]["primary_family"]) != PRIMARY_HYPOTHESES:
        raise ValueError("Holm family must be exactly H1-H3")
    if tuple(cfg["multiplicity"]["excluded_secondary"]) != SECONDARY_HYPOTHESES:
        raise ValueError("H4 must remain outside the primary family")
    if cfg["matched_seeds"] != list(range(1, 11)):
        raise ValueError("matched seed set drift")
    if cfg["hypotheses"]["H4"]["co_primary"]:
        raise ValueError("H4 cannot be co-primary")
    return cfg


PROTOCOL = load_protocol()


def sha256_array(array):
    value = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(value.dtype).encode("ascii"))
    h.update(np.asarray(value.shape, dtype=np.int64).tobytes())
    h.update(value.tobytes())
    return h.hexdigest()


def net_log_returns(simple_returns):
    values = np.asarray(simple_returns, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values <= -1.0):
        raise ValueError("net simple returns must be finite and exceed -1")
    return np.log1p(values)


def construct_contrasts(log_returns):
    c0 = np.asarray(log_returns["C0"], dtype=np.float64)
    c1 = np.asarray(log_returns["C1"], dtype=np.float64)
    r0 = np.asarray(log_returns["R0"], dtype=np.float64)
    r1 = np.asarray(log_returns["R1"], dtype=np.float64)
    if c0.ndim != 1 or c1.shape != c0.shape:
        raise ValueError("C0/C1 must be aligned one-dimensional paths")
    if r0.ndim != 2 or r1.shape != r0.shape or r0.shape[1] != len(c0):
        raise ValueError("R0/R1 must be matched seed-by-day matrices")
    if not all(np.isfinite(x).all() for x in (c0, c1, r0, r1)):
        raise ValueError("log-return path contains a non-finite value")
    contrasts = {
        "H1": r0 - c0[None, :],
        "H2": r1 - r0,
        "H3": r1 - c1[None, :],
        "H4": (r1 - r0) - (c1 - c0)[None, :],
    }
    if tuple(contrasts) != ALL_HYPOTHESES:
        raise AssertionError("hypothesis order drift")
    return contrasts


def stationary_time_indices(n_days, draws, mean_block, rng):
    if n_days <= 1 or draws <= 0 or mean_block <= 1:
        raise ValueError("invalid stationary-bootstrap dimensions")
    starts = rng.integers(0, n_days, size=(draws, n_days), dtype=np.int64)
    continue_block = rng.random((draws, n_days)) >= (1.0 / float(mean_block))
    indices = np.empty((draws, n_days), dtype=np.int64)
    indices[:, 0] = starts[:, 0]
    for day in range(1, n_days):
        indices[:, day] = np.where(
            continue_block[:, day], (indices[:, day - 1] + 1) % n_days, starts[:, day])
    return indices


def make_shared_resample_plan(n_seeds, n_days, draws, mean_block, rng_seed):
    rng = np.random.default_rng(int(rng_seed))
    seed_indices = rng.integers(0, n_seeds, size=(draws, n_seeds), dtype=np.int64)
    time_indices = stationary_time_indices(n_days, draws, mean_block, rng)
    return {
        "seed_indices": seed_indices,
        "time_indices": time_indices,
        "seed_indices_sha256": sha256_array(seed_indices),
        "time_indices_sha256": sha256_array(time_indices),
    }


def shared_bootstrap_draws(contrasts, plan, annualization=252, batch_size=250):
    if tuple(contrasts) != ALL_HYPOTHESES:
        raise ValueError("contrast set/order drift")
    seed_indices = np.asarray(plan["seed_indices"], dtype=np.int64)
    time_indices = np.asarray(plan["time_indices"], dtype=np.int64)
    draws, n_seeds = seed_indices.shape
    n_days = time_indices.shape[1]
    if time_indices.shape[0] != draws:
        raise ValueError("seed/time draw counts differ")
    output = {name: np.empty(draws, dtype=np.float64) for name in ALL_HYPOTHESES}
    for name, matrix in contrasts.items():
        values = np.asarray(matrix, dtype=np.float64)
        if values.shape != (n_seeds, n_days):
            raise ValueError(f"{name} shape differs from shared resampling plan")
        for start in range(0, draws, int(batch_size)):
            end = min(start + int(batch_size), draws)
            sample = values[seed_indices[start:end, :, None], time_indices[start:end, None, :]]
            output[name][start:end] = float(annualization) * sample.mean(axis=(1, 2))
    return output


def holm_adjust(pvalues, family=PRIMARY_HYPOTHESES):
    p = np.asarray([float(pvalues[name]) for name in family], dtype=np.float64)
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be finite and in [0,1]")
    order = np.argsort(p, kind="stable")
    adjusted_sorted, running = np.empty(len(p)), 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted_sorted[rank] = min(1.0, running)
    adjusted = np.empty(len(p))
    adjusted[order] = adjusted_sorted
    return {name: float(adjusted[i]) for i, name in enumerate(family)}


def infer_contrasts(contrasts, plan, protocol=PROTOCOL):
    annualization = int(protocol["primary_endpoint"]["annualization"])
    boot = protocol["bootstrap"]
    draws = shared_bootstrap_draws(contrasts, plan, annualization, boot["batch_size"])
    point = {name: float(annualization * np.asarray(contrasts[name]).mean())
             for name in ALL_HYPOTHESES}
    alpha = float(protocol["multiplicity"]["familywise_alpha"])
    raw_p, intervals = {}, {}
    for name in ALL_HYPOTHESES:
        centered = draws[name] - point[name]
        raw_p[name] = float((1 + np.count_nonzero(np.abs(centered) >= abs(point[name]))) /
                            (1 + len(centered)))
        lo, hi = np.quantile(draws[name], [alpha / 2, 1 - alpha / 2])
        intervals[name] = {"unadjusted_95": [float(lo), float(hi)]}
        if name in PRIMARY_HYPOTHESES:
            m = len(PRIMARY_HYPOTHESES)
            slo, shi = np.quantile(draws[name], [alpha / (2 * m), 1 - alpha / (2 * m)])
            intervals[name]["bonferroni_simultaneous_98_333"] = [float(slo), float(shi)]
    adjusted = holm_adjust(raw_p)
    results = {}
    for name in ALL_HYPOTHESES:
        base = {
            "estimate_annualized_mean_daily_net_log_return_difference": point[name],
            "unadjusted_two_sided_bootstrap_pvalue": raw_p[name],
            **intervals[name],
            "role": protocol["hypotheses"][name]["role"],
        }
        if name in PRIMARY_HYPOTHESES:
            base["holm_adjusted_pvalue_H1_H3_family"] = adjusted[name]
            base["holm_reject_two_sided_0_05"] = bool(adjusted[name] < alpha)
        if name == "H2":
            lower = intervals[name]["bonferroni_simultaneous_98_333"][0]
            base["H2_superiority_rule_satisfied"] = bool(
                point[name] > 0 and adjusted[name] < alpha and lower > 0)
        elif name in ("H1", "H3"):
            base["null_result_may_be_called_parity"] = False
        else:
            base["included_in_Holm_family"] = False
            base["clean_factorial_interaction_claim_allowed"] = False
            base["representation_mismatch"] = (
                "R1 uses current+h8 posteriors while C1 uses causal h1 exposure")
        results[name] = base
    audit = {
        "time_indices_sha256": plan["time_indices_sha256"],
        "seed_indices_sha256": plan["seed_indices_sha256"],
        "shared_seed_and_time_resampling_across_all_contrasts": True,
        "Holm_family": list(PRIMARY_HYPOTHESES),
        "secondary_descriptive": list(SECONDARY_HYPOTHESES),
    }
    return results, audit
