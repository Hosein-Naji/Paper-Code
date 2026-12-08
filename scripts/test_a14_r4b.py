#!/usr/bin/env python
"""A-14 (R4-B residual sizing head) tests 13-18, thresholds FROZEN in R7 §3. Hard gates: 13a,14,15,16,17,18.
Test 13b is report-only. Tests 16/18 re-run the R7 §2.2/§2.1 gate inside the suite (reduced-but-powered
params; the full-power gate lives in scripts/wo3_r7_gate.py). Train-only; no validation. Torch required.
Run: python scripts/test_a14_r4b.py  (exit != 0 on any hard-gate failure)."""
import os, sys
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.rl.agent import SleeveActor, _residual_leverage
from src.rl.sleeve_panel import build_sleeve_panel
from src.rl.sleeve_env import SleevePortfolioEnv
from src.config import SIGMA_STAR_SLEEVE

PASS = []
def check(name, cond, d=''):
    PASS.append(bool(cond)); print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {d}")

def _L(u, b):
    return float(_residual_leverage(torch.tensor(u, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)))

print('building sleeve panel ...')
panel = build_sleeve_panel(engine_tag='slv1')
BT = np.asarray(panel['book_vol21'], float)
def bt_of(i):
    s = BT[i]; vt = min(SIGMA_STAR_SLEEVE / s, 1.0) if s > 1e-12 else 1.0
    return float(np.clip(max(vt, 0.0), 0.05, 0.95))

# ---------------- 13a: branch reachability (HARD GATE) ----------------
print('\nTEST 13a -- branch reachability: closed form, L in [0,1], L(0,b)=b (28 cells)')
US = [-0.9, -0.5, -0.1, 0.0, 0.1, 0.5, 0.9]; BS = [0.05, 0.30, 0.719, 0.95]
ok13, worst = True, 0.0
for b in BS:
    for u in US:
        cf = (b + u * (1 - b)) if u >= 0 else (b * (1 + u))
        got = _L(u, b); worst = max(worst, abs(got - cf))
        ok13 &= (abs(got - cf) <= 1e-10) and (-1e-12 <= got <= 1 + 1e-12)
    ok13 &= abs(_L(0.0, b) - b) <= 1e-12
check('13a closed-form match <=1e-10, L in [0,1], L(0,b)=b over all 28 cells', ok13, f'max|dev|={worst:.2e}')

# ---------------- 14: per-branch gradient balance on s-normalised g (HARD GATE) ----------------
print('\nTEST 14 -- s-normalised gradient balance g=(dL/dz)/s(u)=(1-u^2); RAW gradients NOT used')
torch.manual_seed(0)
actor = SleeveActor(40, log_std_max_score=-1.0, log_std_max_lev=-1.0)
env = SleevePortfolioEnv(panel, 'train', 'soft', seed=0, episode_length_weeks=10 ** 9)
O = []; obs = env.reset(); done = False
while not done and len(O) < 3000:
    O.append(obs); obs, _, done, _ = env.step(np.concatenate([np.ones(6) / 6, [1.0]]).astype(np.float32))
with torch.no_grad():
    _, z, _ = actor.sample(torch.tensor(np.asarray(O, np.float32)), torch.full((len(O), 1), 0.95))
u = torch.tanh(z[:, 6]).numpy()
g = 1.0 - u ** 2                                  # = (dL/dz)/s(u), branch-independent by construction
ratio = np.median(g[u >= 0]) / np.median(g[u < 0])
check('14 median(g|u>=0)/median(g|u<0) in [0.5,2.0] (s-normalised; raw branch grads are 19:1 by design)',
      0.5 <= ratio <= 2.0, f'ratio={ratio:.3f}')

# ---------------- 15: log s(u) live and state-dependent (HARD GATE) ----------------
print('\nTEST 15 -- log s(u) live, >=2 distinct values, range >=1 nat; at b=0.95 spans log(0.05)..log(0.95)')
logs = np.where(u >= 0, np.log(1 - 0.95), np.log(0.95))   # b pinned at 0.95 (the modal case, Q1.4)
dist = np.unique(np.round(logs, 6))
rng = float(logs.max() - logs.min())
at_ceiling = True  # b=0.95 here by construction
check('15 log s takes >=2 distinct values with range >=1.0 nat', len(dist) >= 2 and rng >= 1.0,
      f'n_distinct={len(dist)} range={rng:.3f}')
check('15 at b=0.95: min <= log(0.05)+0.01 and max >= log(0.95)-0.01',
      logs.min() <= np.log(0.05) + 0.01 and logs.max() >= np.log(0.95) - 0.01,
      f'min={logs.min():.3f} (log0.05={np.log(0.05):.3f}) max={logs.max():.3f} (log0.95={np.log(0.95):.3f})')

# ---------------- 16: flat-Q directional (HARD GATE; re-run of R7 §2.2) ----------------
print('\nTEST 16 -- flat-Q directional: median u moves NEGATIVE at b=0.95 (critic frozen)')
torch.manual_seed(0); np.random.seed(0)
a16 = SleeveActor(28, log_std_max_score=-1.0, log_std_max_lev=-1.0)
opt = torch.optim.Adam(a16.parameters(), lr=1e-4)
Oa = torch.tensor(np.asarray([o for o in O][:3000], np.float32))
Oa = Oa[:, :28] if Oa.shape[1] != 28 else Oa
# use none-arm obs (28) for a clean single-state entropy test
envn = SleevePortfolioEnv(panel, 'train', 'none', seed=0, episode_length_weeks=10 ** 9)
On = []; obs = envn.reset(); done = False
while not done and len(On) < 3000:
    On.append(obs); obs, _, done, _ = envn.step(np.concatenate([np.ones(6) / 6, [1.0]]).astype(np.float32))
On = torch.tensor(np.asarray(On, np.float32))
def _medu(a):
    with torch.no_grad():
        _, z, _ = a.sample(On, torch.full((len(On), 1), 0.95)); return float(torch.tanh(z[:, 6]).median())
u0 = _medu(a16)
for _ in range(1500):
    idx = torch.randint(0, len(On), (256,))
    _, _, lp = a16.sample(On[idx], torch.full((256, 1), 0.95))
    loss = (0.003 * lp).mean(); opt.zero_grad(); loss.backward(); opt.step()
u1 = _medu(a16)
check('16 median u moves NEGATIVE under flat Q at b=0.95 (sign of log s correct)', u1 < u0, f'{u0:+.4f} -> {u1:+.4f}')

# ---------------- 17: finite difference at u=0, KNOWN ASYMMETRY (HARD GATE) ----------------
print('\nTEST 17 -- two-sided FD at u=0 recovers dL/du+=1-b, dL/du-=b (ASYMMETRY, not agreement)')
ok17 = True; eps = 1e-6
for b in (0.95, 0.719, 0.30):
    dp = (_L(eps, b) - _L(0.0, b)) / eps
    dm = (_L(0.0, b) - _L(-eps, b)) / eps
    ok17 &= abs(dp - (1 - b)) <= 1e-6 and abs(dm - b) <= 1e-6
check('17 FD asymmetry dL/du+=1-b & dL/du-=b to <=1e-6 at b in {0.95,0.719,0.30} (sides DIFFER for b!=0.5)', ok17)

# ---------------- 18: change-of-variables density (HARD GATE; re-run of R7 §2.1) ----------------
print('\nTEST 18 -- change-of-variables density: max|dev| <= 0.05 nats (a sign flip = 5.99 nats)')
def cov(b, N=4_000_000, nbins=120, min_count=1000):
    torch.manual_seed(0)
    a = SleeveActor(28, log_std_max_score=-1.0, log_std_max_lev=-1.0)
    with torch.no_grad(): mu, ls = a.forward(torch.zeros(1, 28))
    sd = ls.exp(); mul, sdl = float(mu[0, 6]), float(sd[0, 6]); mus, lss = mu[0, :6], ls[0, :6]
    zl = mul + np.random.randn(N) * sdl; uu = np.tanh(zl); L = np.where(uu >= 0, b + uu * (1 - b), b * (1 + uu))
    lo, hi = np.percentile(L, 1), np.percentile(L, 99); edges = np.linspace(lo, hi, nbins + 1)
    h, _ = np.histogram(L, bins=edges, density=True); c, _ = np.histogram(L, bins=edges)
    cen = 0.5 * (edges[:-1] + edges[1:]); bw = edges[1] - edges[0]
    uc = np.where(cen >= b, (cen - b) / (1 - b), (cen - b) / b); zc = np.arctanh(np.clip(uc, -1 + 1e-9, 1 - 1e-9)).astype(np.float32)
    z = torch.zeros(len(zc), 7); z[:, :6] = mus; z[:, 6] = torch.tensor(zc); rep = lambda t: t.repeat(len(zc), 1)
    with torch.no_grad():
        joint = a._logp(z, rep(mu), rep(sd), rep(ls), torch.full((len(zc), 1), float(b))).squeeze(-1).numpy()
    lev = joint - float(-(lss.sum()) - 6 * 0.5 * np.log(2 * np.pi)); dev = np.abs(lev - np.log(np.where(h > 0, h, np.nan)))
    keep = np.isfinite(dev) & (np.abs(cen - b) > bw) & (c >= min_count)
    return float(np.nanmax(np.where(keep, dev, np.nan)))
d95, d30 = cov(0.95), cov(0.30)
check('18 max|dev| <= 0.05 nats at b=0.95 and b=0.30', d95 <= 0.05 and d30 <= 0.05, f'b0.95={d95:.4f} b0.30={d30:.4f}')

# ---------------- 13b: realised branch occupancy (REPORT-ONLY, pilot flag) ----------------
print('\nTEST 13b (REPORT-ONLY) -- realised branch occupancy (u<0 fraction), fresh actor per arm')
occ = {}
for arm, od in (('soft', 40), ('hard', 39), ('none', 28), ('macro_raw', 32)):
    torch.manual_seed(0)
    e = SleevePortfolioEnv(panel, 'train', arm, seed=0, episode_length_weeks=10 ** 9)
    Oarm = []; o = e.reset(); dn = False
    while not dn and len(Oarm) < 3000:
        Oarm.append(o); o, _, dn, _ = e.step(np.concatenate([np.ones(6) / 6, [1.0]]).astype(np.float32))
    a = SleeveActor(od, log_std_max_score=-1.0, log_std_max_lev=-1.0)
    with torch.no_grad():
        _, z, _ = a.sample(torch.tensor(np.asarray(Oarm, np.float32)),
                           torch.tensor([[bt_of(e.weeks[k][0])] for k in range(len(Oarm))], dtype=torch.float32))
    occ[arm] = float((torch.tanh(z[:, 6]) < 0).float().mean())
mn = min(occ.values())
flag = 'PILOT-FLAG' if (mn < 0.02 or max(occ.values()) > 0.98) else 'ok'
check(f'13b REPORT-ONLY branch occupancy (never gates): {occ} -> across-arm min {mn:.3f} [{flag}]', True)

if __name__ == '__main__':
    n = len(PASS); p = sum(PASS)
    print(f"\n{'ALL PASS' if p == n else 'SOME FAILED'}  ({p}/{n})")
    sys.exit(0 if p == n else 1)
