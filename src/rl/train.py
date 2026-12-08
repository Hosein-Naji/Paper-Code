"""Extracted from Final_Project_Code.ipynb (REVISION_PLAN.md Phase 6). Do not edit by hand;
edit the notebook or re-run scripts. Behavior-identical to the verified pipeline."""
import os
import json
import numpy as np
import torch
from ..config import *
from ..determinism import set_global_determinism
from .env import PortfolioEnv, SizerPortfolioEnv
from .fp import FullPortfolioEnv
from .agent import SACAgent


def _is_sleeve_arm(arm):
    return arm in ('sleeves', 'four_cell')


def resolve_arm(arm=None):
    """arm=None -> config ARM (single source of truth). Returns (arm, env_cls, act_dim)."""
    arm = ARM if arm is None else arm
    assert arm in ('sizer', 'full', 'full_portfolio', 'sleeves', 'four_cell'), \
        f"arm must be 'sizer', 'full', 'full_portfolio', 'sleeves' or 'four_cell', got {arm!r}"
    if arm == 'sizer':
        return arm, SizerPortfolioEnv, 1
    if arm == 'full_portfolio':
        return arm, FullPortfolioEnv, NUM_ASSETS + 1
    if arm == 'sleeves':   # DESIGN_V6_SLV1: 6 sleeve scores + leverage
        from .sleeve_env import SleevePortfolioEnv, NUM_SLEEVES
        return arm, SleevePortfolioEnv, NUM_SLEEVES + 1
    if arm == 'four_cell':
        from .four_cell_env import FourCellPortfolioEnv
        return arm, FourCellPortfolioEnv, 7
    return arm, PortfolioEnv, NUM_ASSETS + 1


def make_agent(algo, obs_dim, act_dim, device, arm, learning_starts, total_timesteps,
               alpha_mode=None, fixed_alpha=None, target_entropy=None,
               log_std_max_score=None, log_std_max_lev=None, score_temperature=None, r1_oversample=1.0,
               actor_hidden_dims=(512, 256), critic_hidden_dims=(512, 256)):
    """FP-1 co-equal optimizer factory (DESIGN_FP1.md §6). Buffer capacity for the off-policy
    algorithms is allocated as min(config buffer, total_timesteps + slack): with <= 300k steps a
    1e6 buffer never wraps either way -- identical behavior, no dead multi-GB allocation.
    Iteration-2: alpha_mode / fixed_alpha / target_entropy overridable per run (None -> config)."""
    algo = str(algo).lower()
    assert algo in ('sac', 'ppo', 'td3'), f"algo must be sac|ppo|td3, got {algo!r}"
    if algo == 'sac':
        cap = min(SAC_PARAMS['buffer_size'], int(total_timesteps) + 1000)
        return SACAgent(obs_dim, act_dim, device,
                        init_alpha=SAC_PARAMS['init_alpha'], alpha_lr=SAC_PARAMS['alpha_lr'],
                        gamma=SAC_PARAMS['gamma'], tau=SAC_PARAMS['tau'],
                        actor_lr=SAC_PARAMS['actor_lr'], critic_lr=SAC_PARAMS['critic_lr'],
                        buffer_size=cap, batch_size=SAC_PARAMS['batch_size'],
                        train_freq=SAC_PARAMS['train_freq'],
                        gradient_steps=SAC_PARAMS['gradient_steps'],
                        learning_starts=learning_starts,
                        action_mode={'sizer': 'sizer', 'sleeves': 'sleeve', 'four_cell': 'sleeve'}.get(arm, 'full'),
                        alpha_mode=alpha_mode if alpha_mode is not None else ALPHA_MODE,
                        fixed_alpha=fixed_alpha if fixed_alpha is not None else FIXED_ALPHA,
                        target_entropy=target_entropy if target_entropy is not None else TARGET_ENTROPY,
                        log_std_max_score=(log_std_max_score if log_std_max_score is not None
                                           else LOG_STD_MAX_SCORE),
                        log_std_max_lev=(log_std_max_lev if log_std_max_lev is not None
                                         else LOG_STD_MAX_LEV),
                        score_temperature=score_temperature, r1_oversample=r1_oversample,
                        actor_hidden_dims=actor_hidden_dims, critic_hidden_dims=critic_hidden_dims)
    assert arm == 'full_portfolio', f"{algo} is implemented for the full_portfolio arm only"
    if algo == 'ppo':
        from .ppo import PPOAgent
        return PPOAgent(obs_dim, act_dim, device)
    from .td3 import TD3Agent
    cap = min(TD3_PARAMS['buffer_size'], int(total_timesteps) + 1000)
    return TD3Agent(obs_dim, act_dim, device,
                    params=dict(buffer_size=cap, learning_starts=learning_starts))


def compute_sharpe(returns, ann_factor=252):
    r = np.array(returns)
    # Robust to near-constant (e.g. all-cash) series: their std ~ 0 makes mean/std blow up to a
    # meaningless huge Sharpe. Treat sub-1e-6 daily std as undefined (return 0) and cap at +-20
    # (no real strategy exceeds that; a larger value is a degenerate artifact).
    if len(r) < 2 or r.std() < 1e-6:
        return 0.0
    return float(np.clip(r.mean() / r.std() * np.sqrt(ann_factor), -20.0, 20.0))


def compute_max_drawdown(returns):
    cum = np.cumprod(1 + np.array(returns))
    running_max = np.maximum.accumulate(cum)
    dd = (cum - running_max) / np.maximum(running_max, 1e-12)
    return float(dd.min())


def compute_calmar(returns, ann_factor=252):
    mdd = compute_max_drawdown(returns)
    if mdd >= 0:
        return np.nan
    ann_ret = np.mean(returns) * ann_factor
    return float(ann_ret / abs(mdd))


@torch.no_grad()
def evaluate_on_validation(agent, panel, regime_variant, seed, arm=None):
    """
    Runs one deterministic pass over the full val period.
    Returns a dict of scalar metrics + daily time-series arrays for plotting.
    """
    _, env_cls, _ = resolve_arm(arm)
    env = env_cls(panel, 'val', regime_variant, seed=seed)
    import pandas as pd
    obs = env.reset()
    done = False
    returns_step, turnovers, leverages, dates, regime_labels = [], [], [], [], []
    daily, daily_dates = [], []   # v6 sleeve arm: step = 1 week; collect internal daily returns/dates
    lb_ratio = []                 # R14 §2 (D3): per-decision-day L_t / b_t

    while not done:
        bt_t = float(getattr(env, 'current_bt', float('nan')))   # BEFORE step (step advances it)
        action = (agent.select_action(obs, deterministic=True, b_t=env.current_bt)
                  if _is_sleeve_arm(arm) else agent.select_action(obs, deterministic=True))
        if _is_sleeve_arm(arm) and np.isfinite(bt_t) and bt_t > 1e-12:
            lb_ratio.append(float(action[-1]) / bt_t)   # commanded L at the decision day
        obs, _, done, info = env.step(action)
        returns_step.append(info['portfolio_return'])
        if 'daily_returns' in info:
            daily.extend(list(np.asarray(info['daily_returns'], float)))
            daily_dates.extend(list(info.get('daily_dates', [])))
        turnovers.append(info.get('turnover', 0.0))
        leverages.append(info['leverage'])
        dates.append(info['date'])
        regime_labels.append(info['hard_regime'])

    # daily path for sleeves (ann=252 correct); per-step path otherwise. log_wealth is additive either way.
    returns = np.array(daily) if daily else np.array(returns_step)
    # §7.4 walk-forward fold-mean val log-wealth (calendar-year folds) -- the sleeve selection metric
    ret_dates = daily_dates if daily else dates
    fold_mean_lw = float('nan'); worst_fold_lw = float('nan')
    if len(ret_dates) == len(returns) and len(returns) > 0:
        s = pd.Series(returns, index=pd.DatetimeIndex(ret_dates))
        folds = [float(np.sum(np.log(np.clip(1.0 + s[s.index.year == y].values, 1e-6, None))))
                 for y in sorted(set(s.index.year))]
        fold_mean_lw = float(np.mean(folds)) if folds else float('nan')
        worst_fold_lw = float(np.min(folds)) if folds else float('nan')   # Rev 3.4 2.4: eligibility
    return {
        'sharpe': compute_sharpe(returns),
        # Iteration-2 selection metric: cumulative log-wealth over the val window
        'log_wealth': float(np.sum(np.log(np.clip(1.0 + returns, 1e-6, None)))),
        'fold_mean_logwealth': fold_mean_lw,   # §7.4: sleeve arm selects best.pt on this
        'worst_fold_logwealth': worst_fold_lw,   # Rev 3.4 2.4: min calendar-year fold log-wealth
        'max_drawdown': compute_max_drawdown(returns),
        'calmar': compute_calmar(returns),
        'mean_return': float(returns.mean() * 252),
        'mean_turnover': float(np.mean(turnovers)),
        'mean_leverage': float(np.mean(leverages)),
        # R14 §2 (D3): baseline-relative exposure. The PER-TIMESTEP ratio, median over decision days.
        # NOT mean(L)/mean(b_t): b_t is action-, seed- and arm-independent, so a ratio of means is a
        # pure rescaling of mean(L) -- i.e. the old absolute floor with a different number on it.
        'median_L_over_bt': float(np.median(lb_ratio)) if lb_ratio else float('nan'),
        'mean_L_over_bt': float(np.mean(lb_ratio)) if lb_ratio else float('nan'),
        'returns': returns,
        'turnovers': np.array(turnovers),
        'leverages': np.array(leverages),
        'dates': dates,
        'regime_labels': np.array(regime_labels),
    }


_LOG_COMP = ['gross_exposure', 'reward', 'portfolio_return', 'log_growth', 'r_tc',
             'r_cap_penalty', 'ruined', 'turnover',   # Iter-3: explicit training-time turnover
             'book_tilt', 'book_ret_unit']            # Iter-4: book tilt + per-unit book return


D3_RATIO_FLOOR = 0.05   # R14 §2, frozen: median_t(L_t / b_t) floor for the sleeve arm (WO-8 register)


def _exposure_ok(arm, vm):
    """R14 §2 (D3), frozen: the sleeve arm's cash-collapse guard is the BASELINE-RELATIVE ratio
    median_t(L_t / b_t) >= D3_RATIO_FLOOR, replacing the inherited absolute mean-exposure floor of
    0.05 (a cap-2 era constant). Under R4-B the policy is a residual around b_t, so an absolute floor
    cannot distinguish a policy correctly de-levering in high volatility (L=0.20 at b_t=0.25) from one
    collapsing to cash (L=0.20 at b_t=0.95). The PER-TIMESTEP ratio is required: b_t is action-, seed-
    and arm-independent, so mean(L)/mean(b_t) would be a pure rescaling of mean(L) and therefore the
    absolute floor under another name. Stringency is held constant, not loosened -- the old floor
    mean(L) >= 0.05 against a val mean(b_t) ~ 0.896 implies ~0.056 in ratio units. Legacy non-sleeve
    arms keep the absolute floor byte-for-byte."""
    if not _is_sleeve_arm(arm):
        return bool(vm['mean_leverage'] >= EXPOSURE_FLOOR)
    r = vm.get('median_L_over_bt', float('nan'))
    return bool(np.isfinite(r) and r >= D3_RATIO_FLOOR)


def _checkpoint_eligible(arm, vm):
    """Rev 3.4 §2.4 + R14 §2: sleeve best.pt eligibility -- deployed (baseline-relative exposure per
    _exposure_ok) AND the worst calendar-year fold's terminal wealth exceeds WORST_FOLD_FLOOR (0.70x
    fold start). Non-sleeve arms are always eligible (frozen behavior unchanged)."""
    if not _is_sleeve_arm(arm):
        return True
    wfl = vm.get('worst_fold_logwealth', float('nan'))
    return bool(_exposure_ok(arm, vm) and np.isfinite(wfl) and wfl > np.log(WORST_FOLD_FLOOR))


def _prefer(elig, score, best):
    """An eligible checkpoint always beats a non-eligible one; among equal eligibility the higher
    selection score wins. Non-eligible checkpoints are tracked only while no eligible one exists yet
    (fallback so best.pt is always populated; SELECTION-FAIL is flagged in metric.json at finalize)."""
    if elig:
        return (not best.get('is_eligible', False)) or score > best['score']
    return (not best.get('is_eligible', False)) and score > best['score']


def _cadence(agent, panel, regime_variant, seed, arm, t, acc, history, last_losses, log_f,
             log_interval, val_interval, checkpoint_interval, best_path, ck_path, best,
             early_stop=None):
    """Shared per-step instrumentation / validation / checkpoint cadence (identical across
    the off-policy and PPO loops so all three algorithms produce the same artifacts)."""
    if (t + 1) % log_interval == 0:
        ll = last_losses or {'critic': float('nan'), 'actor': float('nan'),
                             'alpha_val': float('nan'), 'entropy': float('nan')}
        row = [t + 1, np.mean(acc['gross_exposure']), np.mean(acc['reward']),
               np.mean(acc['portfolio_return']), np.mean(acc['log_growth']), np.mean(acc['r_tc']),
               np.mean(acc['r_cap_penalty']), np.mean(acc['ruined']),
               ll['critic'], ll['actor'], ll['alpha_val'], ll.get('entropy', float('nan')),
               ll.get('actor_q_term', float('nan')), ll.get('actor_ent_term', float('nan')),
               np.mean(acc['turnover']), ll.get('score_logstd_mean', float('nan')),
               ll.get('lev_logstd_mean', float('nan')), ll.get('score_capfrac', float('nan')),
               np.mean(acc['book_tilt']),                                   # Iter-4 book tilt
               float(np.std(acc['book_ret_unit']) * np.sqrt(252))]          # Iter-4 realized book vol
        log_f.write(','.join('%.6g' % x for x in row) + '\n')
        history['timestep'].append(t + 1)
        history['gross_exposure'].append(float(np.mean(acc['gross_exposure'])))
        for k in acc:
            acc[k] = []

    if (t + 1) % val_interval == 0:
        vm = evaluate_on_validation(agent, panel, regime_variant, seed, arm=arm)
        history['val_step'].append(t + 1); history['val_sharpe'].append(vm['sharpe'])
        history.setdefault('val_logwealth', []).append(vm['log_wealth'])
        history.setdefault('val_exposure', []).append(vm['mean_leverage'])
        recent_exp = np.mean(history['gross_exposure'][-5:]) if history['gross_exposure'] else float('nan')
        print(f"[{regime_variant}/seed{seed}] step {t+1:,} | val Sharpe={vm['sharpe']:.3f} | "
              f"val logW={vm['log_wealth']:+.3f} | mean exposure={recent_exp:.2f} | "
              f"alpha={float(agent.alpha):.4f}")
        # Iteration-2 item 5: persist a policy-only snapshot at EVERY val interval so future
        # selection-metric audits never require a re-run (atomic temp->rename)
        seed_dir = os.path.dirname(best_path)
        pol_path = os.path.join(seed_dir, f'policy_{t + 1:08d}.pt')
        # R14 §3: fold_mean/worst_fold + the D3 ratio are persisted so checkpoint selection is FULLY
        # REVERSIBLE from stored metadata alone -- without them the online eligibility decision is
        # baked into best.pt and can only be redone by re-running evaluate_on_validation over every
        # snapshot of all 120 runs. Purely additive; no training behaviour changes.
        torch.save({'step': t + 1, 'val_sharpe': vm['sharpe'], 'val_logwealth': vm['log_wealth'],
                    'val_exposure': vm['mean_leverage'],
                    'fold_mean_logwealth': vm.get('fold_mean_logwealth', float('nan')),
                    'worst_fold_logwealth': vm.get('worst_fold_logwealth', float('nan')),
                    'median_L_over_bt': vm.get('median_L_over_bt', float('nan')),
                    'actor': {k_: v_.detach().cpu() for k_, v_ in agent.actor.state_dict().items()}},
                   pol_path + '.tmp')
        os.replace(pol_path + '.tmp', pol_path)
        # Iteration-2 item 4: selection metric = val CUMULATIVE LOG-WEALTH (was val Sharpe, which
        # provably favored lower-growth checkpoints -- checkpoint_audit.csv 2026-07-06); the
        # exposure-floor guard is unchanged. T-gate ACCESS criteria (§2) are unchanged.
        _fm = vm.get('fold_mean_logwealth', float('nan'))
        sel = _fm if (_is_sleeve_arm(arm) and np.isfinite(_fm)) else vm['log_wealth']   # §7.4 fold-mean for sleeves
        score = sel if _exposure_ok(arm, vm) else -1e6 + vm['mean_leverage']   # R14 §2 (D3)
        elig = _checkpoint_eligible(arm, vm)   # Rev 3.4 §2.4: prefer worst-fold-eligible checkpoints
        improved = _prefer(elig, score, best)
        if improved:
            best['score'] = score; best['sharpe'] = vm['sharpe']; best['logwealth'] = vm['log_wealth']
            best['is_eligible'] = elig; best['worst_fold'] = vm.get('worst_fold_logwealth', float('nan'))
            best['step'] = t + 1
            agent.save(best_path, global_step=t + 1, save_buffer=False)
        if early_stop and early_stop.get('enabled') and (t + 1) >= early_stop['earliest_step']:
            if not early_stop.get('armed', False):
                early_stop['armed'] = True
                early_stop['bad_validations'] = 0
            elif improved:
                early_stop['bad_validations'] = 0
            else:
                early_stop['bad_validations'] = int(early_stop.get('bad_validations', 0)) + 1
            if early_stop['bad_validations'] >= early_stop['patience']:
                early_stop['stopped'] = True
                early_stop['stop_step'] = t + 1
                print(f"[{regime_variant}/seed{seed}] EARLY STOP at {t+1:,}; "
                      f"no validation improvement for {early_stop['patience']} checks")

    if (t + 1) % checkpoint_interval == 0:
        agent.save(ck_path, global_step=t + 1, save_buffer=False)
    return bool(early_stop and early_stop.get('stopped', False))


def _train_loop_offpolicy(agent, env, panel, regime_variant, seed, arm, start_step,
                          total_timesteps, log_interval, val_interval, checkpoint_interval,
                          log_f, best_path, ck_path, r1_stress_set=None, r1_weight=1.0,
                          early_stop=None):
    """SAC / TD3: step -> store -> train_step (the agent handles its own update schedule)."""
    obs = env.reset()
    acc = {k: [] for k in _LOG_COMP}
    best = {'score': -np.inf, 'sharpe': -np.inf, 'logwealth': -np.inf, 'is_eligible': False, 'worst_fold': float('nan')}
    last_losses = None
    history = {'timestep': [], 'gross_exposure': [], 'val_step': [], 'val_sharpe': [],
               'val_logwealth': [], 'val_exposure': []}

    completed_step = start_step
    for t in range(start_step, total_timesteps):
        w = 1.0
        if r1_stress_set is not None:   # Rev 3.4 R1: weight this transition by its decision day's stress-set membership
            w = r1_weight if r1_stress_set[env.weeks[env.week_ptr][0]] else 1.0
        if _is_sleeve_arm(arm):   # Rev 3.6 R4-B: b_t-aware action + {z,u,b_t,b_t2,L} storage
            bt = env.current_bt
            action, z_lev = agent.sample_action_sleeve(obs, bt)
            next_obs, reward, done, info = env.step(action)
            bt2 = env.current_bt   # env advanced to the next decision day in step() (held on done -> masked)
            agent.store_transition_sleeve(obs, action, reward, next_obs, float(done), w, z_lev, bt, bt2)
            # R8 §7 pilot instrumentation (train-only; summarised into metric.json for WO-9)
            history.setdefault('pilot_u', []).append(float(np.tanh(z_lev)))
            history.setdefault('pilot_bt', []).append(float(bt))
            history.setdefault('pilot_L', []).append(float(action[-1]))
        else:
            action = agent.select_action(obs, deterministic=False)
            next_obs, reward, done, info = env.step(action)
            agent.store_transition(obs, action, reward, next_obs, float(done), w)
        obs = next_obs
        for k in _LOG_COMP:
            acc[k].append(float(info.get(k, 0.0)))
        # Task 5(a)/T3: per-step TRAINING exposure + STRESS-CONDITIONAL split. Cap saturation in
        # calm/intermediate is Kelly-consistent (train table {calm 3, int 3, stress 0.43}); the
        # pathology to detect is UNCONDITIONAL saturation (no stress de-lever).
        _ge = float(info.get('gross_exposure', 0.0))
        history.setdefault('train_exposure_all', []).append(_ge)
        (history.setdefault('train_exp_stress', []) if int(info.get('hard_regime', 0)) == REGIME_K - 1
         else history.setdefault('train_exp_nonstress', [])).append(_ge)
        if float(info.get('dp_l1', 0.0)) > 0:
            history.setdefault('train_exp_transition', []).append(_ge)
        if done:
            obs = env.reset()
        losses = agent.train_step()
        if losses is not None:
            last_losses = losses
            agent.soft_update_targets()
        completed_step = t + 1
        if _cadence(agent, panel, regime_variant, seed, arm, t, acc, history, last_losses, log_f,
                    log_interval, val_interval, checkpoint_interval, best_path, ck_path, best,
                    early_stop=early_stop):
            break
    return best, history, completed_step


def _train_loop_ppo(agent, env, panel, regime_variant, seed, arm, start_step,
                    total_timesteps, log_interval, val_interval, checkpoint_interval,
                    log_f, best_path, ck_path, r1_stress_set=None, r1_weight=1.0,
                    early_stop=None):
    """PPO: collect `horizon` steps on-policy, compute GAE, run the clipped update, repeat.
    (R1 replay oversampling is off-policy only; the r1_* args are accepted for a uniform loop call
    and ignored -- PPO is on-policy with no replay buffer.)
    Resume restarts collection at the saved global step (a partial rollout at kill time is
    discarded -- documented; affects at most `horizon` steps of experience)."""
    from .ppo import compute_gae
    p = agent.p
    obs = env.reset()
    acc = {k: [] for k in _LOG_COMP}
    best = {'score': -np.inf, 'sharpe': -np.inf, 'logwealth': -np.inf, 'is_eligible': False, 'worst_fold': float('nan')}
    last_losses = None
    history = {'timestep': [], 'gross_exposure': [], 'val_step': [], 'val_sharpe': [],
               'val_logwealth': [], 'val_exposure': []}

    t = start_step
    while t < total_timesteps:
        ro = {'obs': [], 'z': [], 'logp': [], 'rew': [], 'done': [], 'val': []}
        horizon = min(p['horizon'], total_timesteps - t)
        last_done = False
        for _ in range(horizon):
            action, z, logp, v = agent.act_rollout(obs)
            next_obs, reward, done, info = env.step(action)
            ro['obs'].append(obs); ro['z'].append(z); ro['logp'].append(logp)
            ro['rew'].append(float(reward)); ro['done'].append(float(done)); ro['val'].append(v)
            obs = next_obs
            last_done = done
            for k in _LOG_COMP:
                acc[k].append(float(info.get(k, 0.0)))
            if done:
                obs = env.reset()
            _cadence(agent, panel, regime_variant, seed, arm, t, acc, history, last_losses, log_f,
                     log_interval, val_interval, checkpoint_interval, best_path, ck_path, best)
            t += 1
        last_value = 0.0 if last_done else agent.value_of(obs)
        rew_for_gae = agent.scale_rewards(ro['rew'], ro['done'])   # Iter-4 return normalization
        adv, ret = compute_gae(rew_for_gae, ro['val'], ro['done'], last_value,
                               p['gamma'], p['gae_lambda'])
        last_losses = agent.update(ro['obs'], ro['z'], ro['logp'], adv, ret)
        agent.step_count = t
    return best, history, t


def train_single_seed(panel, regime_variant, seed, out_root=None,
                      total_timesteps=None, learning_starts=None,
                      checkpoint_interval=None, log_interval=None, val_interval=None,
                      arm=None, algo='sac',
                      alpha_mode=None, fixed_alpha=None, target_entropy=None,
                      log_std_max_score=None, log_std_max_lev=None, reward_baseline=None,
                      score_temperature=None, bc_init=None, r1_oversample=None,
                      actor_hidden_dims=(512, 256), critic_hidden_dims=(512, 256),
                      early_stopping=None):
    """
    Resumable, idempotent SAC training for one (variant, seed) -- Phase 4 (4.4).
      - per-(variant,seed) directory; atomic DONE marker written LAST on completion
      - checkpoint (atomic temp->rename) holds nets/opts/alpha/step + RNG states + full replay buffer
      - append-only instrumentation log: gross exposure, each reward component, critic/actor/alpha/entropy
      - safe to Ctrl-C and re-run: resumes from the latest checkpoint at the correct GLOBAL step;
        skips entirely if DONE exists.
    """
    arm, env_cls, act_dim = resolve_arm(arm)
    algo = str(algo).lower()
    if out_root is None:   # arm-coherent default (reviewer finding: never point sizer at v3's outputs/sweep)
        if arm == 'full_portfolio':
            out_root = os.path.join(SWEEP_OUT_ROOT_FP, algo)   # per-algo subdirs (DESIGN_FP1.md §6)
        elif arm == 'four_cell':
            out_root = os.path.join('outputs', 'four_cell', 'sweep')
        else:
            out_root = SWEEP_OUT_ROOT_SIZER if arm == 'sizer' else SWEEP_OUT_ROOT
    if total_timesteps is None:    total_timesteps = SAC_PARAMS['total_timesteps']
    if learning_starts is None:    learning_starts = SAC_PARAMS['learning_starts']
    if checkpoint_interval is None: checkpoint_interval = CHECKPOINT_INTERVAL
    if log_interval is None:       log_interval = LOG_INTERVAL
    if val_interval is None:       val_interval = log_interval * 5

    seed_dir = os.path.join(out_root, f'{regime_variant}_seed{seed}')
    os.makedirs(seed_dir, exist_ok=True)
    done_marker = os.path.join(seed_dir, 'DONE')
    ck_path     = os.path.join(seed_dir, 'checkpoint.pt')
    best_path   = os.path.join(seed_dir, 'best.pt')
    log_path    = os.path.join(seed_dir, 'train_log.csv')
    metric_path = os.path.join(seed_dir, 'metric.json')

    if os.path.exists(done_marker):
        m = json.load(open(metric_path)) if os.path.exists(metric_path) else {'variant': regime_variant, 'seed': seed}
        print(f"[{regime_variant}/seed{seed}] DONE exists -> skip "
              f"(best val Sharpe={m.get('best_sharpe', float('nan')):.4f})")
        return m

    set_global_determinism(seed)
    obs_dim = env_cls(panel, 'train', regime_variant, seed=0).obs_dim
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # Rev 3.4 R1: stress-transition replay oversampling (sleeve arm; activated per-run via --r1-oversample)
    _r1w = float(r1_oversample) if r1_oversample else 1.0
    if arm == 'four_cell':
        assert _r1w == 1.0, "four-cell replay must be uniform; stress oversampling is prohibited"
    r1_stress_set = None
    if _r1w > 1.0 and arm == 'sleeves':
        from .sleeve_rules import build_r1_stress_set
        r1_stress_set = build_r1_stress_set(np.asarray(panel['contemporaneous_hard_regime']),
                                            REGIME_K - 1, R1_STRESS_WINDOW_TD)
        print(f"[{regime_variant}/seed{seed}] R1 w={_r1w} on {int(r1_stress_set.sum())}/{len(r1_stress_set)} grid days (stress set S)")
    agent = make_agent(algo, obs_dim, act_dim, device, arm, learning_starts, total_timesteps,
                       alpha_mode=alpha_mode, fixed_alpha=fixed_alpha, target_entropy=target_entropy,
                       log_std_max_score=log_std_max_score, log_std_max_lev=log_std_max_lev,
                       score_temperature=score_temperature, r1_oversample=_r1w,
                       actor_hidden_dims=actor_hidden_dims, critic_hidden_dims=critic_hidden_dims)

    # v6 §7.2: rule-anchored BC warm start (only at a fresh start; a resume checkpoint overrides it)
    if bc_init is not None and os.path.exists(bc_init) and not os.path.exists(ck_path):
        agent.actor.load_state_dict(torch.load(bc_init, map_location=device))
        print(f"[{regime_variant}/seed{seed}] BC warm-start <- {bc_init}")

    start_step = 0
    if os.path.exists(ck_path):
        start_step = agent.load(ck_path)
        print(f"[{algo}/{regime_variant}/seed{seed}] resumed from global step {start_step}")

    env = env_cls(panel, 'train', regime_variant, seed=seed)
    if reward_baseline is not None and hasattr(env, 'reward_baseline'):
        env.reward_baseline = reward_baseline   # Iteration-4: training-reward flag (eval untouched)

    new_log = not os.path.exists(log_path)
    log_f = open(log_path, 'a', buffering=1)   # append-only: partial progress survives interruption
    if new_log:
        log_f.write('step,gross_exposure,reward,net_return,log_growth,tc,cap_penalty,ruin_rate,'
                    'critic_loss,actor_loss,alpha,entropy,actor_q_term,actor_ent_term,'
                    'turnover,score_logstd_mean,lev_logstd_mean,score_capfrac,'
                    'book_tilt,book_vol\n')

    # R9 §4: step-0 (post-BC, pre-gradient) evaluation -- the BC-vs-RL decomposition baseline (soft-none at
    # step 0 vs at convergence). Uses the eval schedule already in place, written down at step 0. Recorded
    # only at a FRESH start (start_step==0) when val is in the schedule (val_interval <= total_timesteps);
    # the train-only pilot sets val_interval >> total_timesteps -> skipped, so NO validation contact there.
    step0_postbc = None
    if _is_sleeve_arm(arm) and start_step == 0 and val_interval and val_interval <= total_timesteps:
        _s0 = evaluate_on_validation(agent, panel, regime_variant, seed, arm=arm)
        step0_postbc = {'step': 0, 'val_sharpe': float(_s0['sharpe']), 'val_logwealth': float(_s0['log_wealth']),
                        'val_mean_leverage': float(_s0['mean_leverage'])}
        print(f"[{regime_variant}/seed{seed}] STEP-0 post-BC: val Sharpe={_s0['sharpe']:.3f} "
              f"logW={_s0['log_wealth']:+.3f} exp={_s0['mean_leverage']:.2f}")

    loop = _train_loop_ppo if algo == 'ppo' else _train_loop_offpolicy
    _es = None
    if early_stopping and bool(early_stopping.get('enabled', False)):
        _es = {'enabled': True, 'earliest_step': int(early_stopping['earliest_step']),
               'patience': int(early_stopping['patience_validations']), 'armed': False,
               'bad_validations': 0, 'stopped': False, 'stop_step': None}
    best, history, completed_steps = loop(
        agent, env, panel, regime_variant, seed, arm, start_step, total_timesteps,
        log_interval, val_interval, checkpoint_interval, log_f, best_path, ck_path,
        r1_stress_set=r1_stress_set, r1_weight=_r1w, early_stop=_es)

    agent.save(ck_path, global_step=completed_steps, save_buffer=False)
    log_f.close()

    # Final deterministic validation pass -> always record a best checkpoint + the gate metric
    # (Iteration-2: selection score = val cumulative log-wealth, exposure floor unchanged)
    final_val = evaluate_on_validation(agent, panel, regime_variant, seed, arm=arm)
    _ffm = final_val.get('fold_mean_logwealth', float('nan'))
    _fsel = _ffm if (_is_sleeve_arm(arm) and np.isfinite(_ffm)) else final_val['log_wealth']
    final_score = _fsel if _exposure_ok(arm, final_val) \
        else -1e6 + final_val['mean_leverage']   # R14 §2 (D3): same gate as the periodic path (:218)
    _felig = _checkpoint_eligible(arm, final_val)   # Rev 3.4 §2.4
    if _prefer(_felig, final_score, best):
        best['score'] = final_score; best['sharpe'] = final_val['sharpe']
        best['logwealth'] = final_val['log_wealth']
        best['is_eligible'] = _felig; best['worst_fold'] = final_val.get('worst_fold_logwealth', float('nan'))
        best['step'] = completed_steps
        agent.save(best_path, global_step=completed_steps, save_buffer=False)
    restored_best = False
    if _es and early_stopping.get('restore_best', True) and os.path.exists(best_path):
        agent.load(best_path, restore_training_state=False)
        agent.save(ck_path, global_step=int(best.get('step', completed_steps)), save_buffer=False)
        restored_best = True
    selected_val = (evaluate_on_validation(agent, panel, regime_variant, seed, arm=arm)
                    if restored_best else final_val)
    best_val_sharpe = best['sharpe']
    val_mean_exposure = float(np.mean(selected_val['leverages']))

    _alpha_mode_used = alpha_mode if alpha_mode is not None else ALPHA_MODE
    metric = {'variant': regime_variant, 'seed': int(seed), 'arm': arm, 'algo': algo,
              'best_sharpe': float(best_val_sharpe),
              'best_logwealth': float(best['logwealth']),
              'selection_metric': ('val_fold_mean_log_wealth' if _is_sleeve_arm(arm)
                                   else 'val_cumulative_log_wealth'),
              'alpha_mode': _alpha_mode_used,
              'alpha': (float(fixed_alpha if fixed_alpha is not None else FIXED_ALPHA)
                        if _alpha_mode_used == 'fixed' else 'auto'),
              'target_entropy': (target_entropy if target_entropy is not None else TARGET_ENTROPY),
              'log_std_max_score': float(log_std_max_score if log_std_max_score is not None else LOG_STD_MAX_SCORE),
              'log_std_max_lev': float(log_std_max_lev if log_std_max_lev is not None else LOG_STD_MAX_LEV),
              'reward_baseline': (reward_baseline if reward_baseline is not None else REWARD_BASELINE),
              'score_temperature': float(score_temperature if score_temperature is not None else FP_SCORE_TEMPERATURE),
              'total_timesteps': int(total_timesteps), 'completed_steps': int(completed_steps),
              'reward_scale': float(REWARD_SCALE),
              'actor_hidden_dims': list(map(int, actor_hidden_dims)),
              'critic_hidden_dims': list(map(int, critic_hidden_dims)),
              'early_stopping': (_es if _es is not None else {'enabled': False}),
              'restored_best_checkpoint': bool(restored_best),
              'best_step': int(best.get('step', completed_steps)),
              'train_mean_exposure': float(np.mean(history['gross_exposure'][-5:])) if history['gross_exposure'] else float('nan'),
              'val_mean_exposure': val_mean_exposure,           # DETERMINISTIC exposure -- the gate metric
              'final_mean_exposure': val_mean_exposure,
              # R14 §2 (D3): the baseline-relative eligibility quantity, persisted per seed so the
              # `none` numeric disclosure block and any post-hoc selection audit can read it without
              # re-running evaluate_on_validation. Reported alongside val_mean_exposure, never instead.
              'median_L_over_bt': float(selected_val.get('median_L_over_bt', float('nan'))),
              'mean_L_over_bt': float(selected_val.get('mean_L_over_bt', float('nan')))}
    metric['selection_fail'] = bool(_is_sleeve_arm(arm) and not best.get('is_eligible', False))   # Rev 3.4 2.4
    metric['best_worst_fold_logwealth'] = float(best.get('worst_fold', float('nan')))
    if _is_sleeve_arm(arm):                                     # Phase 0.2 (WO-1): persist EVERY effective param
        metric['r1_oversample'] = float(_r1w)                  # the documented gap -- was unpersisted (attestation hole)
        metric['sleeve_leverage_max'] = float(SLEEVE_LEVERAGE_MAX)
        # R8 §7 R4-B pilot instrumentation (train-only, per seed): mean/median L, mean L / mean b_t,
        # |u|>0.99 saturation frac, L>0.99 frac, branch occupancy (u<0). Exists now so WO-9 has it.
        _pu = np.asarray(history.get('pilot_u', []), float); _pb = np.asarray(history.get('pilot_bt', []), float)
        _pL = np.asarray(history.get('pilot_L', []), float)
        if len(_pL):
            metric['pilot_r4b'] = {
                'mean_L': float(_pL.mean()), 'median_L': float(np.median(_pL)),
                'mean_L_over_mean_bt': (float(_pL.mean() / _pb.mean()) if _pb.mean() > 0 else float('nan')),
                'frac_abs_u_gt_0.99': float((np.abs(_pu) > 0.99).mean()),
                'frac_L_gt_0.99': float((_pL > 0.99).mean()),
                'branch_occupancy_u_lt_0': float((_pu < 0).mean())}
        if step0_postbc is not None:
            metric['step0_postBC'] = step0_postbc   # R9 §4: BC-vs-RL decomposition baseline (first eval row)
    # Task 5(a): training exposure distribution + L=3 cap-saturation fraction (per seed)
    _te = np.asarray(history.get('train_exposure_all', []), float)
    if len(_te):
        _cap = (SLEEVE_LEVERAGE_MAX if _is_sleeve_arm(arm) else LEVERAGE_MAX) - 0.1
        metric['train_exp_cap_frac'] = float(np.mean(_te >= _cap))   # Rev 3.4: near the arm's leverage cap
        metric['train_exp_pctiles'] = {str(p): float(np.percentile(_te, p)) for p in (10, 50, 90, 99)}
        metric['train_exp_mean'] = float(_te.mean())
    for _mk, _hk in (('train_exp_stress_mean', 'train_exp_stress'),         # T3 stress-conditional
                     ('train_exp_nonstress_mean', 'train_exp_nonstress'),
                     ('train_exp_transition_mean', 'train_exp_transition')):
        _v = history.get(_hk, [])
        if _v:
            metric[_mk] = float(np.mean(_v))
    _tmp = metric_path + '.tmp'
    json.dump(metric, open(_tmp, 'w'), indent=2); os.replace(_tmp, metric_path)
    np.save(os.path.join(seed_dir, 'history.npy'), history)
    with open(done_marker + '.tmp', 'w') as f:
        f.write('done\n')
    os.replace(done_marker + '.tmp', done_marker)   # DONE written LAST, atomically
    print(f"[{regime_variant}/seed{seed}] COMPLETE. best val Sharpe={best_val_sharpe:.4f}, "
          f"final mean exposure={metric['final_mean_exposure']:.2f}")
    return metric


def run_experiment(panel, variants=('soft', 'hard', 'none'), seeds=None, out_root=None,
                   arm=None, algo='sac', bc_init_dir=None, **kw):
    """Sequential sweep over variants x seeds. Each cell is idempotent/resumable via train_single_seed
    (skips DONE, resumes incomplete). Safe to Ctrl-C and re-run with no loss and no duplication.
    bc_init_dir: v6 -- if set, each variant warm-starts from <bc_init_dir>/<variant>/bc_actor.pt (§7.2)."""
    if seeds is None:
        seeds = SEEDS
    summary = {}
    for variant in variants:
        v_bc = (os.path.join(bc_init_dir, variant, 'bc_actor.pt') if bc_init_dir else None)
        sharpes = []
        for seed in seeds:
            m = train_single_seed(panel, variant, seed, out_root=out_root, arm=arm, algo=algo,
                                  bc_init=v_bc, **kw)
            # (kw carries alpha_mode/fixed_alpha/target_entropy/log_std_max_* overrides transparently)
            sharpes.append(float(m.get('best_sharpe', float('nan'))))
        summary[variant] = {'mean_sharpe': float(np.nanmean(sharpes)),
                            'std_sharpe': float(np.nanstd(sharpes)), 'sharpes': sharpes}
        print(f"[{variant}] val Sharpe over {len(sharpes)} seeds: "
              f"{summary[variant]['mean_sharpe']:.3f} +/- {summary[variant]['std_sharpe']:.3f}")
    return summary
