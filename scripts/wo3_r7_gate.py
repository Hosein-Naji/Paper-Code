#!/usr/bin/env python
"""R7 §2 PRE-WO-4 GATE -- two decisive tests of the R4-B Jacobian SIGN in _logp.
  §2.1 change-of-variables density: empirical log-density of L vs the CODE's leverage log_prob (isolated
       from the score dims). A missing/flipped log s displaces the up-branch by |2 log s|=5.99 nats at b=0.95.
  §2.2 flat-Q directional: with Q constant, the actor maximizes entropy; at b=0.95 the wider branch is DOWN
       (room 0.95 vs 0.05), so median u MUST move negative. A sign flip would move it positive.
TRAIN-ONLY inputs; no validation. Run: python scripts/wo3_r7_gate.py
"""
import os, sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.rl.agent import SleeveActor, _residual_leverage


def cov_density_check(b, N=20_000_000, nbins=120, min_count=1000):
    """Compare log(empirical density of L) against the CODE's leverage log_prob (from _logp, score
    constant subtracted). Exclude (a) the single seam bin -- the branch-density jump at L=b is a real
    discontinuity that any finite bin straddling it must smear -- and (b) bins with < min_count samples
    (2-sigma-tail histogram estimation variance, ~1/sqrt(count) in log-density; NOT a code property)."""
    torch.manual_seed(0)
    actor = SleeveActor(28, log_std_max_score=-1.0, log_std_max_lev=-1.0)
    obs = torch.zeros(1, 28)
    with torch.no_grad():
        mu, log_std = actor.forward(obs)
    std = log_std.exp()
    mu_l, std_l = float(mu[0, 6]), float(std[0, 6])
    mu_s, ls_s = mu[0, :6], log_std[0, :6]
    zl = mu_l + np.random.randn(N) * std_l
    u = np.tanh(zl)
    L = np.where(u >= 0, b + u * (1 - b), b * (1 + u))
    lo, hi = np.percentile(L, 1), np.percentile(L, 99)   # central 98%
    edges = np.linspace(lo, hi, nbins + 1)
    hist, _ = np.histogram(L, bins=edges, density=True)
    counts, _ = np.histogram(L, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1] - edges[0]
    uc = np.where(centers >= b, (centers - b) / (1 - b), (centers - b) / b)
    zc = np.arctanh(np.clip(uc, -1 + 1e-9, 1 - 1e-9)).astype(np.float32)
    z = torch.zeros(len(zc), 7); z[:, :6] = mu_s; z[:, 6] = torch.tensor(zc)
    rep = lambda t: t.repeat(len(zc), 1)
    with torch.no_grad():
        joint = actor._logp(z, rep(mu), rep(std), rep(log_std),
                            torch.full((len(zc), 1), float(b))).squeeze(-1).numpy()
    lev_code = joint - float(-(ls_s.sum()) - 6 * 0.5 * np.log(2 * np.pi))
    dev = np.abs(lev_code - np.log(np.where(hist > 0, hist, np.nan)))
    seam = np.abs(centers - b) <= bw
    keep = np.isfinite(dev) & ~seam & (counts >= min_count)
    return dict(b=b, max_dev=float(np.nanmax(np.where(keep, dev, np.nan))),
                max_dev_all=float(np.nanmax(dev)), median_dev=float(np.nanmedian(dev[np.isfinite(dev) & ~seam])),
                kept=int(keep.sum()), nbins=nbins)


def flat_q_directional(steps=2000, batch=256, b=0.95, lr=1e-4, alpha=0.003):
    from src.rl.sleeve_panel import build_sleeve_panel
    from src.rl.sleeve_env import SleevePortfolioEnv
    torch.manual_seed(0); np.random.seed(0)
    panel = build_sleeve_panel(engine_tag='slv1')
    env = SleevePortfolioEnv(panel, 'train', 'none', seed=0, episode_length_weeks=10 ** 9)
    O = []; obs = env.reset(); done = False
    while not done and len(O) < 4000:
        O.append(obs); obs, _, done, _ = env.step(np.concatenate([np.ones(6) / 6, [1.0]]).astype(np.float32))
    O = torch.tensor(np.asarray(O[:4000], np.float32))
    actor = SleeveActor(28, log_std_max_score=-1.0, log_std_max_lev=-1.0)
    opt = torch.optim.Adam(actor.parameters(), lr=lr)
    bt = torch.full((batch, 1), float(b))

    def med_u():
        with torch.no_grad():
            idx = torch.randint(0, len(O), (4000,))
            _, z, _ = actor.sample(O[idx], torch.full((4000, 1), float(b)))
            return float(torch.tanh(z[:, 6]).median()), float(z[:, 6].median())
    u0, z0 = med_u()
    for _ in range(steps):
        idx = torch.randint(0, len(O), (batch,))
        _, _, log_prob = actor.sample(O[idx], bt)
        a_loss = (alpha * log_prob).mean()          # flat Q: q_term is constant -> only entropy+Jacobian act
        opt.zero_grad(); a_loss.backward(); opt.step()
    u1, z1 = med_u()
    return dict(median_u_init=u0, median_u_final=u1, median_z_init=z0, median_z_final=z1,
                moved_negative=bool(u1 < u0))


if __name__ == '__main__':
    print("=== R7 §2.1 change-of-variables density (CODE _logp vs empirical) ===")
    for b in (0.95, 0.30):
        r = cov_density_check(b)
        verdict = 'PASS' if r['max_dev'] <= 0.05 else 'FAIL'
        print(f"  b={b}: max|dev| = {r['max_dev']:.4f} nats (median {r['median_dev']:.4f}; kept {r['kept']}/{r['nbins']} "
              f"bins) -> {verdict} (<=0.05; a sign flip would displace ~5.99 nats at b=0.95)")
    print("\n=== R7 §2.2 flat-Q directional (median u must move NEGATIVE at b=0.95) ===")
    r = flat_q_directional()
    verdict = 'PASS' if r['moved_negative'] else 'FAIL (stop-and-report: sign error)'
    print(f"  median u: init {r['median_u_init']:+.4f} -> final {r['median_u_final']:+.4f}  "
          f"(median z: {r['median_z_init']:+.3f} -> {r['median_z_final']:+.3f}) -> {verdict}")
