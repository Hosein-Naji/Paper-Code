"""Versioned four-cell confirmatory inference with shared market-time resampling.

One optimizer-seed resample and one stationary-block time path are generated per draw and reused
for every seed row and all H1-H4 contrast matrices. This preserves matched policies and the common
market path. It intentionally does not use ``src.inference._boot_draws``, whose time-index array has
a separate seed dimension.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "config" / "four_cell_confirmatory_protocol.yaml"
HYPOTHESES = ("H1", "H2", "H3", "H4")


def load_protocol(path=PROTOCOL_PATH):
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["protocol_id"] == "four_cell_confirmatory_v2"
    assert cfg["protocol_status"] == "post_validation_pre_holdout_frozen"
    assert list(cfg["hypotheses"]) == list(HYPOTHESES)
    assert cfg["multiplicity"]["family"] == list(HYPOTHESES)
    assert float(cfg["multiplicity"]["familywise_alpha"]) == 0.05
    assert cfg["multiplicity"]["method"] == "Holm_step_down"
    boot = cfg["bootstrap"]
    assert int(boot["draws"]) == 10_000
    assert int(boot["expected_block_length_trading_days"]) == 21
    assert bool(boot["common_time_path_across_seeds_policies_hypotheses"])
    assert bool(boot["common_seed_indices_across_hypotheses"])
    assert cfg["matched_seeds"] == list(range(1, 11))
    assert cfg["cells"] == ["C0", "C1", "R0", "R1"]
    return cfg


PROTOCOL = load_protocol()


def sha256_array(array):
    a = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("ascii"))
    h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
    h.update(a.tobytes())
    return h.hexdigest()


def net_log_returns(simple_returns):
    """Convert finite net simple returns to net log returns without dropping observations."""
    r = np.asarray(simple_returns, dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("net simple returns contain NaN or Inf")
    if np.any(r <= -1.0):
        raise ValueError("log1p requires every net simple return to exceed -1")
    out = np.log1p(r)
    if not np.isfinite(out).all():
        raise ValueError("net log returns contain NaN or Inf")
    return out


def assert_identical_ordered_dates(date_paths):
    """Require byte-identical ordered date encodings across every policy/seed path."""
    if not date_paths:
        raise ValueError("no date paths supplied")
    encoded = {}
    reference = None
    for name, dates in date_paths.items():
        arr = np.asarray([str(x) for x in dates], dtype="U32")
        if arr.ndim != 1 or len(arr) == 0:
            raise ValueError(f"{name}: invalid date path")
        raw = np.ascontiguousarray(arr).tobytes()
        encoded[name] = hashlib.sha256(raw).hexdigest()
        if reference is None:
            reference = arr
        elif not np.array_equal(arr, reference):
            raise AssertionError(f"ordered dates differ for {name}")
    assert len(set(encoded.values())) == 1, "date bytes are not identical across paths"
    return {"n_days": int(len(reference)), "ordered_dates_sha256": next(iter(encoded.values())),
            "path_hashes": encoded}


def construct_contrasts(log_returns):
    """Construct the exact seed-by-day H1-H4 matrices from aligned net log-return paths."""
    c0 = np.asarray(log_returns["C0"], dtype=np.float64)
    c1 = np.asarray(log_returns["C1"], dtype=np.float64)
    r0 = np.asarray(log_returns["R0"], dtype=np.float64)
    r1 = np.asarray(log_returns["R1"], dtype=np.float64)
    if c0.ndim != 1 or c1.shape != c0.shape:
        raise ValueError("C0/C1 must be common one-dimensional paths")
    if r0.ndim != 2 or r1.shape != r0.shape or r0.shape[1] != len(c0):
        raise ValueError("R0/R1 must be matched seed-by-day matrices aligned to C0/C1")
    if not all(np.isfinite(x).all() for x in (c0, c1, r0, r1)):
        raise ValueError("log-return paths contain NaN or Inf")

    conventional_increment = c1 - c0
    contrasts = {
        "H1": r0 - c0[None, :],
        "H2": r1 - r0,
        "H3": r1 - c1[None, :],
        "H4": (r1 - r0) - conventional_increment[None, :],
    }
    expected_h4 = contrasts["H2"] - conventional_increment[None, :]
    assert np.array_equal(contrasts["H4"], expected_h4), "H4 is not the exact difference-in-differences"
    assert all(x.shape == r0.shape for x in contrasts.values())
    return contrasts


def stationary_time_indices(n_days, draws, mean_block, rng):
    """One circular stationary-block time path per draw; deliberately no seed dimension."""
    if n_days <= 1 or draws <= 0 or mean_block <= 1:
        raise ValueError("invalid stationary-bootstrap dimensions")
    starts = rng.integers(0, n_days, size=(draws, n_days), dtype=np.int64)
    continue_block = rng.random((draws, n_days)) >= (1.0 / float(mean_block))
    idx = np.empty((draws, n_days), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for t in range(1, n_days):
        idx[:, t] = np.where(continue_block[:, t], (idx[:, t - 1] + 1) % n_days,
                             starts[:, t])
    return idx


def make_shared_resample_plan(n_seeds, n_days, draws, mean_block, rng_seed):
    """Generate the one common seed/time resampling plan used by all four hypotheses."""
    rng = np.random.default_rng(int(rng_seed))
    seed_idx = rng.integers(0, n_seeds, size=(draws, n_seeds), dtype=np.int64)
    time_idx = stationary_time_indices(n_days, draws, mean_block, rng)
    assert seed_idx.shape == (draws, n_seeds)
    assert time_idx.shape == (draws, n_days), "time paths must not have a seed dimension"
    return {
        "seed_indices": seed_idx,
        "time_indices": time_idx,
        "seed_indices_sha256": sha256_array(seed_idx),
        "time_indices_sha256": sha256_array(time_idx),
        "rng_seed": int(rng_seed),
        "draws": int(draws),
        "mean_block": int(mean_block),
    }


def shared_bootstrap_draws(contrasts, plan, annualization=252, batch_size=250):
    """Apply identical seed and time indices to every contrast, in bounded-memory batches."""
    if tuple(contrasts) != HYPOTHESES:
        raise AssertionError(f"contrast order must be {HYPOTHESES}")
    seed_idx = np.asarray(plan["seed_indices"], dtype=np.int64)
    time_idx = np.asarray(plan["time_indices"], dtype=np.int64)
    draws, n_seeds = seed_idx.shape
    if time_idx.shape[0] != draws:
        raise ValueError("seed/time draw counts differ")
    n_days = time_idx.shape[1]
    output = {name: np.empty(draws, dtype=np.float64) for name in HYPOTHESES}
    for name, matrix in contrasts.items():
        D = np.asarray(matrix, dtype=np.float64)
        if D.shape != (n_seeds, n_days):
            raise ValueError(f"{name}: contrast shape {D.shape} does not match resampling plan")
        for start in range(0, draws, int(batch_size)):
            end = min(start + int(batch_size), draws)
            # time_idx has shape (draw, day), so broadcasting applies the exact same ordered time
            # path to every selected seed within a draw. seed_idx preserves matched contrast rows.
            sample = D[seed_idx[start:end, :, None], time_idx[start:end, None, :]]
            output[name][start:end] = float(annualization) * sample.mean(axis=(1, 2))
    return output


def holm_adjust(pvalues, family=HYPOTHESES):
    """Holm step-down adjusted p-values, returned in the fixed hypothesis order."""
    p = np.asarray([float(pvalues[h]) for h in family], dtype=np.float64)
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be finite and in [0,1]")
    order = np.argsort(p, kind="stable")
    adjusted_sorted = np.empty(len(p), dtype=np.float64)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p) - rank) * p[index])
        adjusted_sorted[rank] = min(1.0, running)
    adjusted = np.empty(len(p), dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return {h: float(adjusted[i]) for i, h in enumerate(family)}


def infer_contrasts(contrasts, plan, protocol=PROTOCOL):
    """Return H1-H4 point estimates, centered-null p-values, CIs, Holm decisions, and audit hashes."""
    boot_cfg = protocol["bootstrap"]
    mult = protocol["multiplicity"]
    annualization = int(protocol["primary_endpoint"]["annualization"])
    draws = shared_bootstrap_draws(contrasts, plan, annualization=annualization,
                                   batch_size=int(boot_cfg["batch_size"]))
    point = {h: float(annualization * np.asarray(contrasts[h]).mean()) for h in HYPOTHESES}
    alpha = float(mult["familywise_alpha"])
    m = len(HYPOTHESES)
    raw_p = {}
    intervals = {}
    for h in HYPOTHESES:
        centered_null = draws[h] - point[h]  # linear endpoint: exact centered-null bootstrap draw
        raw_p[h] = float((1 + np.count_nonzero(np.abs(centered_null) >= abs(point[h]))) /
                         (1 + len(centered_null)))
        lo, hi = np.quantile(draws[h], [alpha / 2, 1 - alpha / 2])
        slo, shi = np.quantile(draws[h], [alpha / (2 * m), 1 - alpha / (2 * m)])
        intervals[h] = {"unadjusted_95": [float(lo), float(hi)],
                        "bonferroni_simultaneous_98_75": [float(slo), float(shi)]}
    adjusted = holm_adjust(raw_p)
    results = {}
    for h in HYPOTHESES:
        simultaneous_lo = intervals[h]["bonferroni_simultaneous_98_75"][0]
        positive = point[h] > 0
        holm_reject = adjusted[h] < alpha
        simultaneous_positive = simultaneous_lo > 0
        superiority = bool(positive and holm_reject and simultaneous_positive)
        results[h] = {
            "estimate_annualized_net_log_return_difference": point[h],
            "unadjusted_two_sided_bootstrap_pvalue": raw_p[h],
            "holm_adjusted_pvalue": adjusted[h],
            **intervals[h],
            "effect_sign": "positive" if point[h] > 0 else ("negative" if point[h] < 0 else "zero"),
            "holm_reject_two_sided_0_05": bool(holm_reject),
            "simultaneous_interval_entirely_above_zero": bool(simultaneous_positive),
            "superiority_rule_satisfied": superiority,
        }
    time_hash = plan["time_indices_sha256"]
    seed_hash = plan["seed_indices_sha256"]
    audit = {
        "time_indices_shape": list(np.asarray(plan["time_indices"]).shape),
        "seed_indices_shape": list(np.asarray(plan["seed_indices"]).shape),
        "time_indices_sha256": time_hash,
        "seed_indices_sha256": seed_hash,
        "time_index_sha256_by_hypothesis": {h: time_hash for h in HYPOTHESES},
        "seed_index_sha256_by_hypothesis": {h: seed_hash for h in HYPOTHESES},
        "byte_identical_time_indices_across_hypotheses": True,
        "one_time_path_per_draw_shared_across_seed_rows": True,
    }
    assert len(set(audit["time_index_sha256_by_hypothesis"].values())) == 1
    assert np.asarray(plan["time_indices"]).ndim == 2
    return results, audit
