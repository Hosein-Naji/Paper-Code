"""Canonical configuration loaded from config/config.yaml.

Exposes the same constant names the notebook's Stage-3 config cell defines, so the extracted
modules (src/rl, src/regimes, src/eval) use one source of truth. Edit config/config.yaml, not here.
"""
import os
import pandas as pd
import yaml

_HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(os.path.dirname(_HERE), "config", "config.yaml")

with open(CONFIG_PATH, "r", encoding="utf-8") as _f:
    CFG = yaml.safe_load(_f)

# ---- determinism ----
GLOBAL_SEED = int(CFG["seed"])

# ---- arm selection ----
# 'full_portfolio' = FP-1 primary (DESIGN_FP1.md); 'sizer' = v4/v5 arm; 'full' = v3 arm.
ARM = str(CFG.get("arm", "full"))
assert ARM in ("sizer", "full", "full_portfolio"), \
    f"config: arm must be 'sizer', 'full' or 'full_portfolio', got {ARM!r}"

# ---- split dates ----
_s = CFG["split"]
TRAIN_START = pd.Timestamp(_s["train_start"]); TRAIN_END = pd.Timestamp(_s["train_end"])
VAL_START = pd.Timestamp(_s["val_start"]);     VAL_END = pd.Timestamp(_s["val_end"])
TEST_START = pd.Timestamp(_s["test_start"]);   TEST_END = pd.Timestamp(_s["test_end"])
# 3.1/4.4: confirmatory-only holdout (2026H1 data extension); optional, None if absent from config
HOLDOUT_START = pd.Timestamp(_s["holdout_start"]) if _s.get("holdout_start") else None
HOLDOUT_END = pd.Timestamp(_s["holdout_end"]) if _s.get("holdout_end") else None

# ---- regime engine ----
_r = CFG["regime"]
PRIMARY_K = int(_r["primary_k"])
K_GRID = tuple(_r["k_grid"])
JOINT_FEATURES = list(_r["joint_features"])
HMM_RESTARTS = int(_r["hmm_restarts"]); HMM_MAX_ITER = int(_r["hmm_max_iter"])
HMM_TRAIN_END = TRAIN_END
HMM_VAL_END = VAL_END
REGIME_ENGINE = str(_r.get("engine", "weekly"))
assert REGIME_ENGINE in ("weekly", "daily"), f"config: regime.engine must be 'weekly' or 'daily', got {REGIME_ENGINE!r}"

# ---- DESIGN_V6_SLV1 §3.1 engine-side macro (release-lagged; excluded from soft/hard/none obs) ----
_me = CFG.get("macro_engine", {})
MACRO_ENGINE_SOURCE = str(_me.get("source", "macro_features_daily_fred.csv"))
MACRO_ENGINE_COLS = list(_me.get("columns", ["vix", "credit_spread", "yield_curve", "financial_stress"]))
MACRO_RELEASE_LAGS = dict(_me.get("release_lags_td",
                                  {"vix": 0, "vix_change": 0, "yield_curve": 1,
                                   "credit_spread": 1, "financial_stress": 5}))

# ---- FP-1 full-portfolio arm (DESIGN_FP1.md) ----
_fp = CFG.get("fp", {})
FP_WEIGHT_GRID = float(_fp.get("weight_grid", 0.001))
FP_LEVERAGE_GRID = float(_fp.get("leverage_grid", 0.01))
FP_SCORE_TEMPERATURE = float(_fp.get("score_temperature", 1.0))
FP_FREEZE_DAYS = int(_fp.get("freeze_days", 20))
FP_CALIBRATION_TAU = _fp.get("calibration_tau", None)   # None -> select on val (Brier)
FP_CALIBRATION_TAU_GRID = list(_fp.get("calibration_tau_grid", [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]))

# ---- reward ----
_w = CFG["reward"]
REWARD_TYPE = _w.get("type", "log_wealth")
REWARD_SCALE = float(_w["reward_scale"])
LAMBDA_CAP = float(_w["lambda_cap"])
TRANSACTION_COST_RATE = float(_w["transaction_cost_rate"])
MAX_SINGLE_WEIGHT = float(_w["max_single_weight"])
LEVERAGE_MIN = float(_w["leverage_min"]); LEVERAGE_MAX = float(_w["leverage_max"])
SLEEVE_LEVERAGE_MAX = float(_w.get("sleeve_leverage_max", 2.0))   # Rev 3.4 (D2): sleeve-arm cap (env clip + SleeveActor squash)
# Rev 3.6 R4-B: FROZEN residual-head baseline sigma* (train-window std of the log book return, ddof=1).
# Do NOT re-derive at runtime; this is the pinned value (METHODOLOGY §4.2 / PREREG §5 / resolved_config.
# r4b_baseline). Independently reproduced this build via sleeve_calibration to 1e-15. The env computes
# b_t = clip(clip(sigma*/book_vol21, 0, 1), 0.05, 0.95) from this constant + the RAW (unclipped, lagged)
# book_vol21 -- action- and seed-independent, identical across all six arms.
SIGMA_STAR_SLEEVE = 0.012385248516052499
REWARD_BASELINE = str(_w.get("reward_baseline", "none"))   # Iteration-4: 'none' | 'ew' (training only)
assert REWARD_BASELINE in ("none", "ew"), f"config: reward_baseline must be 'none'|'ew', got {REWARD_BASELINE!r}"

# ---- financing + margin-call (v2) ----
_f = CFG["financing"]
RF_ANNUAL = float(_f["rf_annual"]); RF_DAILY = RF_ANNUAL / 252.0
MARGIN_SPREAD_ANNUAL = float(_f["margin_spread_annual"])
MARGIN_RATE_DAILY = (RF_ANNUAL + MARGIN_SPREAD_ANNUAL) / 252.0
RUIN_LEVEL = float(_f["ruin_level"]); RUIN_PENALTY = float(_f["ruin_penalty"])  # RUIN_PENALTY: frozen v4/v5/FP-1 arms only
MAINTENANCE_MARGIN = float(_f.get("maintenance_margin", 0.25))   # v4 leverage-consistent margin call
# ---- Rev 3.4 (D1): sleeve-arm forced partial deleveraging (replaces the terminal margin call) ----
FORCED_SALE_COST = float(_f.get("forced_sale_cost_mult", 2.0)) * TRANSACTION_COST_RATE   # 20 bps on liquidated notional
DELEV_TARGET_RATIO = 1.0 / SLEEVE_LEVERAGE_MAX   # e*: post-liquidation equity/position target -> delever back to sleeve L_max

# ---- v4 rule baselines (train-calibrated; DESIGN_v4.md item 8) ----
_b = CFG.get("baselines", {})
KELLY_FRACTION = float(_b.get("kelly_fraction", 0.5))
BASELINE_VOL_WINDOW = int(_b.get("vol_window", 21))

# ---- observation (v2) ----
USE_MACRO = bool(CFG.get("observation", {}).get("use_macro", False))
# DESIGN_V6_SLV1 Rev 3.2: uniform observation clipping ('train_p1p99' | 'none')
OBS_CLIP = str(CFG.get("observation", {}).get("obs_clip", "none"))

# DESIGN_V6_SLV1 Task 4: recorded/frozen theta for the sleeve eval (None -> compute from train+val)
_se = CFG.get("sleeve_eval", {})
THETA_P75 = _se.get("theta_p75", None)
THETA_P90 = _se.get("theta_p90", None)
THETA_NOTE = str(_se.get("theta_note", ""))

# ---- SAC / training ----
_a = CFG["sac"]
NUM_ASSETS = int(_a["num_assets"]); REGIME_K = int(_a["regime_k"])
EPISODE_LENGTH_TRAIN = int(_a["episode_length_train"])
LEVERAGE_INIT = float(_a["leverage_init"])
ACTOR_LOG_STD_INIT = float(_a["actor_log_std_init"])
TARGET_ENTROPY_SCALE = float(_a["target_entropy_scale"])
CHECKPOINT_INTERVAL = int(_a["checkpoint_interval"]); LOG_INTERVAL = int(_a["log_interval"])
PARALLEL_WORKERS = 1
ACTOR_LR = float(_a["actor_lr"]); CRITIC_LR = float(_a["critic_lr"])
EXPOSURE_FLOOR = float(_a.get("exposure_floor", 0.05))   # v2: cash-collapse guard for best.pt selection
WORST_FOLD_FLOOR = float(_a.get("worst_fold_floor", 0.70))   # Rev 3.4 2.4: worst calendar-year fold terminal-wealth eligibility
R1_STRESS_OVERSAMPLE = float(_a.get("r1_stress_oversample", 4.0))   # Rev 3.4 R1: replay weight on the stress set (activated per-run)
R1_STRESS_WINDOW_TD = int(_a.get("r1_stress_window_td", 10))        # Rev 3.4 R1: +N td after each stress entry in S

ALPHA_MODE = str(_a.get("alpha_mode", "auto"))
assert ALPHA_MODE in ("auto", "fixed"), f"config: sac.alpha_mode must be 'auto' or 'fixed', got {ALPHA_MODE!r}"
FIXED_ALPHA = float(_a.get("fixed_alpha", 0.1))
# Iteration-2: explicit auto-alpha target entropy; None -> -dim(A) * TARGET_ENTROPY_SCALE (-113)
TARGET_ENTROPY = _a.get("target_entropy", None)
TARGET_ENTROPY = float(TARGET_ENTROPY) if TARGET_ENTROPY is not None else None
# Iteration-3: per-head actor log_std upper caps (score dims vs leverage dim)
LOG_STD_MAX_SCORE = float(_a.get("log_std_max_score", 0.0))
LOG_STD_MAX_LEV = float(_a.get("log_std_max_leverage", 0.0))

SAC_PARAMS = dict(
    actor_lr=ACTOR_LR, critic_lr=CRITIC_LR, buffer_size=int(_a["buffer_size"]),
    batch_size=int(_a["batch_size"]), tau=float(_a["tau"]), gamma=float(_a["gamma"]),
    train_freq=int(_a["train_freq"]), gradient_steps=int(_a["gradient_steps"]),
    learning_starts=int(_a["learning_starts"]), total_timesteps=int(_a["total_timesteps"]),
    init_alpha=float(_a["init_alpha"]), alpha_lr=float(_a["alpha_lr"]), target_entropy=None,
)

# ---- FP-1 co-equal optimizers (DESIGN_FP1.md §6) ----
_ppo = CFG.get("ppo", {})
PPO_PARAMS = dict(
    clip=float(_ppo.get("clip", 0.2)), gae_lambda=float(_ppo.get("gae_lambda", 0.95)),
    horizon=int(_ppo.get("horizon", 2048)), epochs=int(_ppo.get("epochs", 10)),
    minibatch=int(_ppo.get("minibatch", 64)), entropy_coef=float(_ppo.get("entropy_coef", 0.01)),
    lr=float(_ppo.get("lr", 3e-4)), value_coef=float(_ppo.get("value_coef", 0.5)),
    max_grad_norm=float(_ppo.get("max_grad_norm", 0.5)), gamma=float(_a["gamma"]),
    normalize_returns=bool(_ppo.get("normalize_returns", True)),   # Iteration-4
)
_td3 = CFG.get("td3", {})
TD3_PARAMS = dict(
    actor_lr=float(_td3.get("actor_lr", 1e-4)), critic_lr=float(_td3.get("critic_lr", 3e-4)),
    policy_delay=int(_td3.get("policy_delay", 2)), target_noise=float(_td3.get("target_noise", 0.2)),
    noise_clip=float(_td3.get("noise_clip", 0.5)),
    exploration_noise=float(_td3.get("exploration_noise", 0.1)),
    buffer_size=int(_td3.get("buffer_size", 1_000_000)), batch_size=int(_td3.get("batch_size", 256)),
    learning_starts=int(_td3.get("learning_starts", 10_000)),
    tau=float(_a["tau"]), gamma=float(_a["gamma"]),
)

# ---- sweep ----
SEEDS = list(CFG["sweep"]["seeds"])
VARIANTS = tuple(CFG["sweep"]["variants"])
SWEEP_OUT_ROOT = CFG["sweep"]["out_root"]
SWEEP_OUT_ROOT_SIZER = CFG["sweep"].get("out_root_sizer", "outputs/sweep_v4")
SWEEP_OUT_ROOT_SIZER_DAILY = CFG["sweep"].get("out_root_sizer_daily", "outputs/sweep_v5")
SWEEP_OUT_ROOT_FP = CFG["sweep"].get("out_root_fp", "outputs/sweep_fp1")

assert REGIME_K == PRIMARY_K, "config: sac.regime_k must equal regime.primary_k"
