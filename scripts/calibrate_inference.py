#!/usr/bin/env python
"""R10 §3 -- synthetic calibration suite for the confirmatory inference machinery (src/inference.py).
FROZEN thresholds (written before any calibration number existed); a failure is a STOP-AND-REPORT (fix the
estimator, never move the bar). Synthetic data only; no real contrast, no test window.

  1. Bootstrap coverage: nominal 95% CIs achieve empirical coverage in [0.93, 0.97] over >=1000 reps, under
     a known null, a known non-null, and an autocorrelated design.
  2. FWER under Holm(4): family-wise rejection rate <= 0.06 at nominal 0.05 over >=1000 reps under a global null.
  3. Seed-clustering sanity: the hierarchical CI is materially WIDER than a naive pooled CI when between-seed
     variance is strong (else the seed level is being silently pooled).

  python scripts/calibrate_inference.py [--reps 1000] [--B 600]
"""
import os, sys, json, argparse, time
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.inference import hier_seed_block_ci, boot_pvalue, holm_reject

NS, ND, BLOCK = 20, 200, 21   # 20 seeds x real block length x representative U_sw-val series length


def gen_panel(mu, seed_sd, ar, noise_sd, rng):
    """(NS, ND) panel, grand-mean parameter mu, N(0,seed_sd) seed effects, stationary AR(1) within-seed."""
    D = np.empty((NS, ND))
    for s in range(NS):
        e = np.empty(ND); e[0] = rng.normal(0, noise_sd)
        innov = rng.normal(0, noise_sd * np.sqrt(1 - ar ** 2), ND)
        for t in range(1, ND):
            e[t] = ar * e[t - 1] + innov[t]
        D[s] = mu + rng.normal(0, seed_sd) + e
    return D


def coverage(mu, seed_sd, ar, reps, B, base_seed):
    rng = np.random.default_rng(base_seed)
    hit = 0
    for r in range(reps):
        D = gen_panel(mu, seed_sd, ar, 1.0, rng)
        lo, hi, _ = hier_seed_block_ci(D, B=B, mean_block=BLOCK, alpha=0.05, seed=int(rng.integers(1e9)))
        hit += (lo <= mu <= hi)
    return hit / reps


def fwer_holm(reps, B, base_seed):
    rng = np.random.default_rng(base_seed)
    rej = 0
    for r in range(reps):
        pv = []
        for k in range(4):                                  # m = 4 Family A tests, global null
            D = gen_panel(0.0, 0.5, 0.3, 1.0, rng)
            pv.append(boot_pvalue(D, B=B, mean_block=BLOCK, seed=int(rng.integers(1e9)), null=0.0))
        rej += bool(holm_reject(pv, alpha=0.05, m=4).any())
    return rej / reps


def seed_clustering(B, base_seed, reps=40):
    """Strong between-seed variance: hierarchical (seed-resampling) CI width vs naive pooled (i.i.d. over all
    seed-days) CI width. Hier must be materially wider."""
    rng = np.random.default_rng(base_seed)
    ratios = []
    for r in range(reps):
        D = gen_panel(0.0, seed_sd=1.0, ar=0.0, noise_sd=0.3, rng=rng)   # seed variance >> within
        lo, hi, _ = hier_seed_block_ci(D, B=B, mean_block=BLOCK, alpha=0.05, seed=int(rng.integers(1e9)))
        w_hier = hi - lo
        flat = D.reshape(-1)
        r2 = np.random.default_rng(int(rng.integers(1e9)))
        boot = flat[r2.integers(0, flat.size, (B, flat.size))].mean(1)   # pooled i.i.d. resample
        w_pool = float(np.percentile(boot, 97.5) - np.percentile(boot, 2.5))
        ratios.append(w_hier / w_pool)
    return float(np.median(ratios))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=1000); ap.add_argument('--B', type=int, default=600)
    a = ap.parse_args(); t0 = time.time()
    print(f"R10 §3 calibration | reps={a.reps} B={a.B} | panel {NS}x{ND} block {BLOCK}")

    res = {}
    print("\n[1] Bootstrap coverage (target [0.93, 0.97]):")
    res['cov_null_iid'] = coverage(0.0, 0.5, 0.0, a.reps, a.B, 1)
    res['cov_nonnull'] = coverage(0.15, 0.5, 0.0, a.reps, a.B, 2)
    res['cov_autocorr'] = coverage(0.0, 0.5, 0.5, a.reps, a.B, 3)
    for k in ('cov_null_iid', 'cov_nonnull', 'cov_autocorr'):
        ok = 0.93 <= res[k] <= 0.97
        print(f"    {k:16s} = {res[k]:.3f}   {'PASS' if ok else 'FAIL'}")

    print("\n[2] FWER under Holm(4) (target <= 0.06):")
    res['fwer'] = fwer_holm(a.reps, max(400, a.B // 2), 4)
    print(f"    fwer = {res['fwer']:.3f}   {'PASS' if res['fwer'] <= 0.06 else 'FAIL'}")

    print("\n[3] Seed-clustering sanity (hier/pooled width ratio, target > 1.5):")
    res['hier_over_pool'] = seed_clustering(a.B, 5)
    print(f"    hier/pool width = {res['hier_over_pool']:.2f}   {'PASS' if res['hier_over_pool'] > 1.5 else 'FAIL'}")

    passed = (all(0.93 <= res[k] <= 0.97 for k in ('cov_null_iid', 'cov_nonnull', 'cov_autocorr'))
              and res['fwer'] <= 0.06 and res['hier_over_pool'] > 1.5)
    res['ALL_PASS'] = bool(passed); res['reps'] = a.reps; res['B'] = a.B
    os.makedirs('outputs/inference_calibration', exist_ok=True)
    json.dump(res, open('outputs/inference_calibration/calibration.json', 'w'), indent=2)
    print(f"\n{'ALL CALIBRATION CHECKS PASS' if passed else 'CALIBRATION FAILURE -- STOP AND REPORT'} "
          f"({time.time() - t0:.0f}s)")
    sys.exit(0 if passed else 1)


if __name__ == '__main__':
    main()
