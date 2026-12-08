"""DESIGN_V6_SLV1 §7.2 (Rev 3.3) -- rule-anchored behavior cloning with a UNIFORM REGULARIZED
protocol for all six arms. Clone each arm's SleeveActor to its matched rule's action path on TRAIN
(targets = availability-EW sleeve weights + the matched rule's leverage L_t); RL warm-starts here.

Rev 3.3 protocol (identical recipe, every arm): weight decay + EARLY STOPPING on a held-out tail of
TRAIN (last ~tail_frac of train weeks; early-stop criterion = leverage-tracking RMSE on that tail).
VAL IS NEVER USED IN BC FITTING -- the acceptance bar (no ruin on val + anchor tracking) is checked
on val only AFTER fitting. Weight decay is chosen from a tiny grid on the train-tail criterion only,
the SAME value for all arms.

Anchors: soft->SoftRegimeVolTarget, hard->HardRegimeVolTarget, none/macro_raw->VolTarget. Placebo
symmetry is automatic (the placebo panel carries a shuffled regime block). Pre-registered fallback
(macro_raw only, if the bar is still unmet): initialize macro_raw from none's accepted clone with the
four macro input connections zero-initialized -> BC-time behavior identical to none's clone (no ruin
by construction)."""
import os
import numpy as np
import torch
from ..config import *
from .sleeve_env import SleevePortfolioEnv, NUM_SLEEVES
from .sleeve_rules import ew_sleeve_weights, sleeve_calibration, matched_leverage_fn
from .agent import SleeveActor

WD_GRID = (1e-5, 1e-4, 1e-3)
TAIL_FRAC = 0.18   # last ~18% of the (time-ordered) train weeks = held-out train-tail

# WO-5 (Rev 3.6 R4-B) frozen BC constants -- R16 §1 ruling (supersedes R15's 0.90)
# R16 sized the bound against MARGIN, not against another sample maximum: 0.85 gives 0.100 headroom =
# 1.93x the worst observed at-bound scatter (0.05187, macro_raw) and 2.32x the worst p99 excess, at a
# cost of 0.005 leverage at the modal b=0.95 (L 0.99750 -> 0.99250) and a 2.85x sizing gradient vs
# u=0.95. R15's 0.90 gave only 0.96x the worst scatter and macro_raw breached on 1 of 652 samples.
# Authorised pre-stated fallback if any clone still breaches at 0.85: drop to 0.80 (0.150 headroom,
# 2.89x) and refit. A breach surviving 0.80 is structural and must be reported, not laddered further.
U_TARGET_BOUND = 0.85    # targets clipped in u-SPACE to +-this
U_INIT_BOUND = 0.95      # the fitted clone must satisfy |u| <= 0.95 ...
U_ASSERT_TOL = 1e-5      # ... to this tolerance (kills float32 dust at ~6e-8; 2 orders below any real breach)


def collect_rule_trajectory(panel, variant, calib, period='train'):
    """Step the variant's env under its matched rule; record (obs, target action, b_t) at each week.
    period is ALWAYS 'train' for BC fitting -- val is never touched.

    R14 §1 (Option A, pre-results CORRECTION -- not a design change): episode_length_weeks=10**9 so the
    collector spans the FULL train period (652 decision weeks). Previously the argument was omitted, so
    SleevePortfolioEnv's constructor default of 52 applied and reset() drew a single random 52-week
    episode -- 8.0% of train (2016-03-21..2017-03-17), a calm window with 2 stress weeks of 52. That
    compressed the per-arm teacher separation ~4.7x and never exposed the clone to a de-levered
    baseline (window min b_t 0.920 vs full-train 0.240). Same defect class as the run_sleeve_rule fix
    (run log row 61 §5). The specification always intended BC to be fit on the training period.

    Rev 3.6 R4-B (WO-5): b_t is recorded per decision week because the residual sizing map L(u, b_t) --
    and hence the actor's forward -- is state-dependent. It is read from env.current_bt BEFORE the
    step (the env advances it to the next decision day inside step()).
    """
    assert period == 'train', "BC fits on TRAIN only (val is the post-fit acceptance check)"
    env = SleevePortfolioEnv(panel, period, variant, seed=0, episode_length_weeks=10 ** 9)
    lev_fn = matched_leverage_fn(variant, calib)
    obs = env.reset(); done = False
    O, A, B = [], [], []
    while not done:
        day0 = env.weeks[env.week_ptr][0]
        L = float(lev_fn(panel, day0))
        w = ew_sleeve_weights(panel, day0, env.members)
        act = np.concatenate([w, [L]]).astype(np.float32)
        O.append(obs.copy()); A.append(act); B.append(env.current_bt)
        obs, _, done, _ = env.step(act)
    return (np.asarray(O, np.float32), np.asarray(A, np.float32),
            np.asarray(B, np.float32).reshape(-1, 1))


def u_of_L(L, b):
    """Invert the R4-B residual map: the u that would command leverage L at baseline b."""
    L = np.asarray(L, np.float64); b = np.asarray(b, np.float64)
    return np.where(L >= b, (L - b) / np.maximum(1.0 - b, 1e-12), L / np.maximum(b, 1e-12) - 1.0)


def L_of_u(u, b):
    """The R4-B residual map (numpy mirror of agent._residual_leverage)."""
    u = np.asarray(u, np.float64); b = np.asarray(b, np.float64)
    return np.where(u >= 0, b + u * (1.0 - b), b * (1.0 + u))


def clip_targets(A, B):
    """R15 §2 (FROZEN): clip the leverage target in **u-SPACE** to +-U_TARGET_BOUND, then map back to L.
    This SUPERSEDES the earlier L-space clip [0.0025, 0.9975] -- which is REMOVED, not layered on top,
    because two clips in two spaces is exactly how the R14 conflict arose.

    Why u-space at 0.90 rather than an L-space bound. The teacher is a volatility-target rule, so its
    commanded L falls with b: when VolTarget < 0.95 it wants L ~ b and u_target ~ 0; when VolTarget >=
    0.95 it wants full investment, b sits at its 0.95 clip and u_target lands on exactly 0.95. The
    target distribution is bimodal at {0, 0.95}, i.e. it sits ON the constraint boundary -- so the
    substantive |u| breaches measured at R14 were fit SCATTER around a boundary target (placebo_hard
    overshot 0.95000006 by 0.0427), not target breaches. Re-expressing the bound could not fix that;
    the remedy has to create HEADROOM. 0.90 leaves 0.05 below the 0.95 assertion, just above the worst
    observed scatter, costs 0.0025 of leverage at the modal b=0.95 (L 0.99750 -> 0.99500), and nearly
    doubles the sizing gradient dL/dz = s(u)(1-u^2) at init. Decisively, it makes the initialisation
    gradient regime UNIFORM ACROSS ARMS -- accept-and-disclose would have started hard at 0.889 and
    placebo_hard at 0.993, an arm-dependent gradient asymmetry of the same class as the prev_L clip
    bounds removed at R9.

    Only the REGRESSION TARGET is clipped; the executed teacher path is the unmodified rule, so the BC
    trajectory and its val acceptance readout stay comparable to the rule baselines.
    Returns (clipped copy of A, n_clipped)."""
    A = A.copy()
    b = np.asarray(B, np.float64).reshape(-1)
    u_raw = u_of_L(A[:, NUM_SLEEVES], b)
    u_clip = np.clip(u_raw, -U_TARGET_BOUND, U_TARGET_BOUND)
    n_clipped = int((u_raw != u_clip).sum())
    A[:, NUM_SLEEVES] = L_of_u(u_clip, b).astype(A.dtype)
    return A, n_clipped


def implied_u(actor, O, device, batch=4096):
    """The deterministic policy's implied residual u = tanh(mu_lev) on the given observations. Taken
    from the actor's OWN forward (not by inverting L), so it is exact in the saturation regime being
    measured -- inverting L would lose precision exactly where the bound matters."""
    us = []
    with torch.no_grad():
        for i in range(0, len(O), batch):
            mu, _ = actor.forward(torch.tensor(O[i:i + batch], device=device))
            us.append(torch.tanh(mu[..., NUM_SLEEVES]).cpu().numpy())
    return np.concatenate(us) if us else np.zeros(0, np.float32)


def _fit_clone(O_fit, A_fit, B_fit, O_tail, A_tail, B_tail, obs_dim, device, wd, score_temperature=1.0,
               lr=1e-3, batch=256, max_epochs=800, patience=40, seed=0,
               actor_hidden_dims=(512, 256)):
    """Fit on the FIT split with weight decay; EARLY STOP on the train-TAIL leverage-tracking RMSE.
    Returns (best actor, best_tail_lev_rmse, best_epoch).

    Rev 3.6 R4-B (WO-5): act_deterministic now takes the frozen per-step baseline b_t, which is threaded
    into BOTH the training forward and the tail-RMSE forward. Passing a wrong/constant b_t on either
    side would fit the residual against a baseline the env never uses."""
    torch.manual_seed(seed); np.random.seed(seed)
    actor = SleeveActor(obs_dim, score_temperature=score_temperature,
                        hidden_dims=actor_hidden_dims).to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=lr, weight_decay=float(wd))
    Of, Af = torch.tensor(O_fit, device=device), torch.tensor(A_fit, device=device)
    Bf = torch.tensor(B_fit, device=device)
    Ot, At = torch.tensor(O_tail, device=device), torch.tensor(A_tail, device=device)
    Bt = torch.tensor(B_tail, device=device)
    n = len(O_fit)
    best_rmse, best_state, best_epoch, bad = float('inf'), None, -1, 0
    for ep in range(max_epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = ((actor.act_deterministic(Of[idx], Bf[idx]) - Af[idx]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            tail_rmse = float(torch.sqrt(((actor.act_deterministic(Ot, Bt)[:, NUM_SLEEVES]
                                          - At[:, NUM_SLEEVES]) ** 2).mean()))
        if tail_rmse < best_rmse - 1e-5:
            best_rmse, best_epoch, bad = tail_rmse, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    actor.load_state_dict(best_state)
    return actor, best_rmse, best_epoch


def _split(O, A, B, tail_frac=TAIL_FRAC):
    s = int(len(O) * (1.0 - tail_frac))   # time-ordered: first = fit, last tail_frac = train-tail
    return O[:s], A[:s], B[:s], O[s:], A[s:], B[s:]


def select_weight_decay(panel, variants, device, score_temperature=1.0, grid=WD_GRID, seed=0):
    """Pick ONE weight decay (same for all arms) minimizing the AVG train-tail leverage RMSE over
    the given arms. Train-tail criterion only -- val is never read.

    R14 §1: follows the Option A coverage automatically (same collector). Selecting the shared weight
    decay on a calm 52-week window while fitting on full train would be incoherent."""
    calib = sleeve_calibration(panel)
    table = {}
    for wd in grid:
        rmses = []
        for v in variants:
            O, A, B = collect_rule_trajectory(panel, v, calib, 'train')
            A, _ = clip_targets(A, B)
            Of, Af, Bf, Ot, At, Bt = _split(O, A, B)
            _, tail_rmse, _ = _fit_clone(Of, Af, Bf, Ot, At, Bt, O.shape[1], device, wd,
                                         score_temperature=score_temperature, seed=seed)
            rmses.append(tail_rmse)
        table[float(wd)] = float(np.mean(rmses))
    best_wd = min(table, key=table.get)
    return best_wd, table


def run_bc_for_variant(panel, variant, out_dir, device=None, weight_decay=1e-4,
                       score_temperature=1.0, seed=0):
    """Clone one arm under the Rev 3.3 protocol; save the BC actor. Returns (bc_path, diag)."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    calib = sleeve_calibration(panel)
    O, A_raw, B = collect_rule_trajectory(panel, variant, calib, 'train')
    A, n_clipped = clip_targets(A_raw, B)
    obs_dim = O.shape[1]
    Of, Af, Bf, Ot, At, Bt = _split(O, A, B)
    actor, tail_rmse, best_ep = _fit_clone(Of, Af, Bf, Ot, At, Bt, obs_dim, device, weight_decay,
                                           score_temperature=score_temperature, seed=seed)
    with torch.no_grad():
        pred = actor.act_deterministic(torch.tensor(O, device=device),
                                       torch.tensor(B, device=device)).cpu().numpy()
    lev_rmse = float(np.sqrt(np.mean((pred[:, NUM_SLEEVES] - A[:, NUM_SLEEVES]) ** 2)))
    w_mae = float(np.mean(np.abs(pred[:, :NUM_SLEEVES] - A[:, :NUM_SLEEVES])))
    # WO-5 / R15 §2: the FITTED clone must satisfy |u| <= U_INIT_BOUND to tolerance U_ASSERT_TOL.
    # Asserted on u DIRECTLY (from the actor's own forward), never inferred from the target clip --
    # the R14 conflict was precisely that a target-space bound does not constrain fit scatter.
    u = implied_u(actor, O, device)
    u_absmax = float(np.abs(u).max()) if len(u) else 0.0
    n_u_breach = int((np.abs(u) > U_INIT_BOUND + U_ASSERT_TOL).sum())
    # D3 (R14 §2): per-timestep ratio, NOT mean(L)/mean(b_t) -- reported on the BC clone so the
    # 0.05 catastrophe floor can be sanity-checked against a policy known to sit near u ~ 0.
    ratio = pred[:, NUM_SLEEVES] / np.maximum(B[:, 0], 1e-12)
    os.makedirs(out_dir, exist_ok=True)
    bc_path = os.path.join(out_dir, 'bc_actor.pt')
    tmp = bc_path + '.tmp'
    torch.save({k: v.detach().cpu() for k, v in actor.state_dict().items()}, tmp)
    os.replace(tmp, bc_path)
    diag = dict(variant=variant, obs_dim=int(obs_dim), n_samples=int(len(O)),
                n_fit=int(len(Of)), n_tail=int(len(Ot)),
                weight_decay=float(weight_decay), train_tail_lev_rmse=tail_rmse, best_epoch=int(best_ep),
                leverage_rmse=lev_rmse, sleeve_weight_mae=w_mae,
                mean_target_leverage=float(A[:, NUM_SLEEVES].mean()),
                n_targets_clipped=int(n_clipped),
                u_absmax=u_absmax, n_u_breach=n_u_breach, u_median=float(np.median(u)),
                bt_min=float(B.min()), bt_mean=float(B.mean()),
                median_L_over_bt=float(np.median(ratio)), mean_L_over_bt=float(np.mean(ratio)))
    return bc_path, diag


def macro_raw_from_none(none_bc_path, out_dir, obs_dim_macro=32, obs_dim_none=28,
                        score_temperature=1.0, device=None):
    """Pre-registered §7.2 fallback: build the macro_raw clone from none's accepted clone with the
    four macro input connections (the last 4 obs dims) ZERO-initialized -- so its forward on
    [base(28), macro(4)] equals none's forward on base(28) exactly (no ruin by construction)."""
    device = device or torch.device('cpu')
    n_macro = obs_dim_macro - obs_dim_none
    none_sd = torch.load(none_bc_path, map_location=device)
    macro = SleeveActor(obs_dim_macro, score_temperature=score_temperature).to(device)
    msd = macro.state_dict()
    for k in msd:
        if k == 'net.0.weight':                      # Linear(obs_dim_macro,512); none is (512,28)
            w = torch.zeros_like(msd[k])
            w[:, :obs_dim_none] = none_sd[k]         # base columns copied
            w[:, obs_dim_none:] = 0.0                # the 4 macro columns inert
            msd[k] = w
        else:
            msd[k] = none_sd[k]                       # every other layer identical (same shapes)
    macro.load_state_dict(msd)
    os.makedirs(out_dir, exist_ok=True)
    bc_path = os.path.join(out_dir, 'bc_actor.pt')
    tmp = bc_path + '.tmp'
    torch.save({k: v.detach().cpu() for k, v in macro.state_dict().items()}, tmp)
    os.replace(tmp, bc_path)
    return bc_path
