#!/usr/bin/env python
"""Rev 3.6a R1 + consolidated riders (R3-spec, R6-R11) -- freeze ALL train/val-derived evaluation
constants PRE-SWEEP into a committed, hashed artifact (config/eval_frozen_constants_rev36a.json,
git-tracked). Train/val only; NO test window. A constant computed AFTER results exist is
indistinguishable from a tuned one, so these are frozen now.

Sections: (R1a/R6) entropy threshold + full distribution + episode census; (R1b/R7) Panel-C
risk-match target + CAPPED rule; (R1c/R9) M3 block-shuffle spec + empirical persistence check;
(R1d/R8) M5 train-mean-posterior neutral + M5b in-distribution one-hot masks (states 0/1/2);
(R10/R11) high-uncertainty week subsets (max_k p_k < 0.9; any-day + decision-day); (R3-spec)
Family-B bootstrap/inference spec recorded.

    python scripts/freeze_eval_constants_rev36a.py
"""
import os, sys, json, hashlib
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); os.chdir(ROOT)
from src.config import REGIME_K, TRAIN_START, TRAIN_END, VAL_START, VAL_END   # noqa: E402
from src.rl.sleeve_panel import build_sleeve_panel                            # noqa: E402
from src.rl.sleeve_env import SleevePortfolioEnv                             # noqa: E402
from src.rl.panel import (_block_permutation_within, _circular_shift_within,    # noqa: E402
                          _train_val_test_bounds)

OUT = os.path.join('config', 'eval_frozen_constants_rev36a.json')
M3_BLOCK_LEN = 30                                # R9-spec: val empirical mean dwell 30.2, rounded
M3_SEEDS = list(range(20260724, 20260744))       # R9-spec: 20 frozen shuffle seeds
# R13 (M3b) PRIMARY alignment-destruction ablation = within-period CIRCULAR SHIFT. Frozen rule:
# 20 evenly-spaced fractions of EACH period length in [0.10, 0.90]; realized offset = round(f*T_period),
# each constrained to [60, T_period-60] td (>=60 from 0 and from T_period => no near-identity shift).
M3B_FRACTIONS = [round(float(f), 4) for f in np.linspace(0.10, 0.90, 20)]
UNC = 0.9          # R10/R11 high-uncertainty: max_k p_k < 0.9 (Rev 3.4 §6.2 probe go-gate constant)
MERGE_GAP_TD = 10  # episode merge gap (td), same [.,+10] convention as U_sw


def episodes(day_indices, gap=MERGE_GAP_TD):
    """Merged-cluster census: # maximal runs of sorted day-indices where a gap > `gap` td splits."""
    d = np.sort(np.asarray(day_indices, int))
    if len(d) == 0:
        return 0
    return int(1 + np.sum(np.diff(d) > gap))


def dwell_stats(labels):
    """Run-length (dwell) distribution of a 1-D integer label series."""
    labels = np.asarray(labels, int)
    runs = []
    if len(labels):
        c = 1
        for i in range(1, len(labels)):
            if labels[i] == labels[i - 1]:
                c += 1
            else:
                runs.append(c); c = 1
        runs.append(c)
    runs = np.asarray(runs) if runs else np.array([0])
    return dict(mean=float(runs.mean()), median=float(np.median(runs)),
                p90=float(np.percentile(runs, 90)), max=int(runs.max()), n_runs=int(len(runs)))


def period_weeks(panel, period):
    env = SleevePortfolioEnv(panel, period, 'none', seed=0, episode_length_weeks=10 ** 9)
    return env.weeks


def main():
    panel = build_sleeve_panel(engine_tag='slv1')
    grid = pd.DatetimeIndex(panel['dates'])
    H = np.asarray(panel['slv1_entropy'], float)
    soft_t1 = np.asarray(panel['slv1_soft_t1'], float)
    maxp = soft_t1.max(1)
    hard = np.asarray(panel['contemporaneous_hard_regime'], int)
    masks = {'train': (grid >= TRAIN_START) & (grid <= TRAIN_END),
             'val': (grid >= VAL_START) & (grid <= VAL_END)}
    vs = panel['valid_start_idx']

    # ---- (R1a/R6) entropy threshold + distribution + episode census (train, val) ----
    entropy = {}
    for per, m in masks.items():
        wk = period_weeks(panel, per)
        dec = np.array([w[0] for w in wk], int)
        Hdec = H[dec]
        pct = {f'p{p}': float(np.percentile(Hdec, p)) for p in (50, 75, 90, 95, 99)}
        pct['max'] = float(Hdec.max())
        frac = {f'gt_{t}': float((Hdec > t).mean()) for t in (0.01, 0.05, 0.10)}
        ep = {f'episodes_gt_{t}': episodes(dec[Hdec > t]) for t in (0.01, 0.05, 0.10)}
        entropy[per] = {'n_decision_weeks': int(len(dec)), 'H_decision_pctiles': pct,
                        'frac_decision_days': frac, 'episode_census': ep}
    p75_tr = entropy['train']['H_decision_pctiles']['p75']
    degeneracy = bool(p75_tr < 0.01)

    # ---- (R1b/R7) Panel-C risk-match target + CAPPED rule ----
    simple = np.expm1(np.asarray(panel['daily_returns'], float)); av = np.asarray(panel['availability'], float)
    members = panel['sleeve_members']
    sret = np.zeros((len(grid), len(members)))
    for k, mem in enumerate(members):
        w = av[:, mem]; wsum = w.sum(1); wsum[wsum == 0] = 1.0
        sret[:, k] = (np.nan_to_num(simple[:, mem]) * w).sum(1) / wsum
    ew_sleeve = sret.mean(1)
    tr_valid = np.where(masks['train'] & (np.arange(len(grid)) >= vs))[0]
    target_vol = float(np.log1p(ew_sleeve[tr_valid]).std(ddof=1))

    # ---- (R1d/R8) M5 neutral + M5b one-hot masks (states 0/1/2) ----
    hard_t1 = np.asarray(panel['slv1_hard_t1'], int)
    freqs = [float((hard_t1[tr_valid] == s).mean()) for s in range(REGIME_K)]
    modal = int(np.argmax(freqs))
    m5 = {
        'M5_primary_note': 'R8: PRIMARY masking = M5b (in-distribution one-hot of the train-modal state); '
                           'M5 (train-mean posterior) retained as OOD-caveated secondary',
        'M5_train_mean_posterior_OOD_secondary': [float(x) for x in soft_t1[tr_valid].mean(0)],
        'M5b_modal_state': modal, 'M5b_onehot': [1.0 if s == modal else 0.0 for s in range(REGIME_K)],
        'onehot_state0': [1.0, 0.0, 0.0], 'onehot_state1': [0.0, 1.0, 0.0], 'onehot_state2': [0.0, 0.0, 1.0],
        'train_state_frequencies': freqs,
        'derived_feature_train_means': {
            'entropy': float(H[tr_valid].mean()), 'dp_l1': float(np.asarray(panel['slv1_dp_l1'], float)[tr_valid].mean()),
            'sigma_mix': float(np.asarray(panel['slv1_sigma_mix'], float)[tr_valid].mean()),
            'switch': float(np.asarray(panel['slv1_switch'], float)[tr_valid].mean()),
            'sigma_argmax': float(np.asarray(panel['slv1_sigma_argmax'], float)[tr_valid].mean()),
            'macro_raw': [float(x) for x in np.asarray(panel['macro_raw'], float)[tr_valid].mean(0)]}}

    # ---- (R1c/R9-spec) M3 RESPECIFIED: WITHIN-period block shuffle, block=30, 20 frozen seeds ----
    pbounds = _train_val_test_bounds(grid)
    m3 = {'label': 'within-period block shuffle of the regime channel -- preserves marginals exactly; '
                   'SHORTENS dwell materially (val 30.2->18.0 td, train 120.9->33.5 td); destroys '
                   'alignment with market state',
          'role': 'SECONDARY alignment ablation (retained with the dwell-distortion caveat; R13 M3b is PRIMARY)',
          'scheme': 'src.rl.panel._block_permutation_within (per-period; NO cross-train/val/test bleed)',
          'block_len_td': M3_BLOCK_LEN, 'seeds': M3_SEEDS, 'n_seeds': len(M3_SEEDS), 'persistence_check': {}}
    for per, (s, e) in (('train', pbounds[0]), ('val', pbounds[1])):
        rng_idx = np.arange(s, e)                              # full period range (marginals exact over this)
        vidx = rng_idx[rng_idx >= vs]                         # valid (read) days -> dwell diagnostic
        pre = dwell_stats(hard[vidx])
        post_means = []; marg_ok = True
        for sd in M3_SEEDS:
            hs = hard[_block_permutation_within(len(grid), pbounds, block=M3_BLOCK_LEN, seed=sd)]
            post_means.append(dwell_stats(hs[vidx])['mean'])
            marg_ok &= bool(np.array_equal(np.bincount(hard[rng_idx], minlength=REGIME_K),
                                           np.bincount(hs[rng_idx], minlength=REGIME_K)))
        m3['persistence_check'][per] = {'dwell_pre_mean': pre['mean'],
                                        'dwell_post_mean_over_seeds': float(np.mean(post_means)),
                                        'dwell_post_std_over_seeds': float(np.std(post_means)),
                                        'marginals_preserved_exactly': marg_ok}

    # ---- (R13) M3b PRIMARY alignment-destruction ablation: WITHIN-period CIRCULAR SHIFT ----
    def _autocorr1(a):
        a = np.asarray(a, float)
        return 0.0 if a.std() == 0 else float(np.corrcoef(a[:-1], a[1:])[0, 1])

    m3b = {'label': 'within-period circular shift (rotation) of the regime channel -- preserves marginals '
                    'EXACTLY and dwell/autocorrelation up to a SINGLE wrap seam; destroys alignment with '
                    'market state without the dwell distortion of the block shuffle',
           'role': 'PRIMARY alignment-destruction ablation (M3 block-shuffle demoted to SECONDARY)',
           'scheme': 'src.rl.panel._circular_shift_within (per-period rotation; NO cross-train/val/test bleed)',
           'offset_rule': '20 evenly-spaced fractions of EACH period length in [0.10, 0.90]; '
                          'offset = round(f * T_period); constrained to [60, T_period-60] td',
           'dwell_definition': 'mean run length of the integer hard-label series over the READ (valid) days '
                               '[valid_start_idx, period_end); a run = maximal consecutive-equal labels; '
                               'dwell = valid_days / n_runs (identical to the M3 dwell_stats)',
           'test_offset_derivation': 'test offsets = [round(f * T_test) for f in fractions]; T_test = number '
                                     'of test trading days in the panel grid; DERIVED AT THE GATED READOUT '
                                     'ONLY -- not precomputed here (no pre-test computation of any test quantity)',
           'fractions': M3B_FRACTIONS, 'n_offsets': len(M3B_FRACTIONS),
           'realized_offsets_td': {}, 'persistence_check': {}}
    for per, (s, e) in (('train', pbounds[0]), ('val', pbounds[1])):
        n = e - s
        rng_idx = np.arange(s, e)
        vidx = rng_idx[rng_idx >= vs]
        vstart = max(s, int(vs)); m_valid = e - vstart      # valid sub-range (burn-in excluded)
        offsets = [int(round(f * n)) for f in M3B_FRACTIONS]
        assert all(60 <= o <= n - 60 for o in offsets), \
            f'M3b {per}: offset outside [60, {n - 60}] -- widen the fraction band ({offsets})'
        pre = dwell_stats(hard[vidx]); pre_ac = _autocorr1(hard[vidx])
        per_offset, post_dw, post_ac, be_dw, marg_ok = [], [], [], [], True
        for o in offsets:
            hs = hard[_circular_shift_within(len(grid), pbounds, offset=o)]
            ds = dwell_stats(hs[vidx]); post_dw.append(ds['mean']); post_ac.append(_autocorr1(hs[vidx]))
            # burn-in-EXCLUDED readout: rotate ONLY the valid sub-range [vstart, e) -> the channel's own dwell
            hv = hard.copy(); jj = np.arange(m_valid)
            hv[vstart:e] = hard[vstart:e][(jj + (o % m_valid)) % m_valid]
            be_dw.append(dwell_stats(hv[vidx])['mean'])
            per_offset.append({'offset_td': int(o), 'offset_in_dwells': round(o / pre['mean'], 1),
                               'n_runs_post': int(ds['n_runs']), 'dwell_post': round(float(ds['mean']), 2),
                               'seam_dn_runs': int(ds['n_runs'] - pre['n_runs'])})
            marg_ok &= bool(np.array_equal(np.bincount(hard[rng_idx], minlength=REGIME_K),
                                           np.bincount(hs[rng_idx], minlength=REGIME_K)))
        m3b['realized_offsets_td'][per] = offsets
        m3b['persistence_check'][per] = {
            'period_len_td': int(n), 'valid_days': int(len(vidx)), 'burn_in_td': int(vstart - s),
            'n_runs_pre': int(pre['n_runs']), 'dwell_pre_mean': pre['mean'],
            'offset_in_dwell_units': [round(o / pre['mean'], 1) for o in offsets],
            'dwell_post_MEDIAN_over_offsets': float(np.median(post_dw)),
            'dwell_post_mean_over_offsets': float(np.mean(post_dw)),
            'dwell_post_std_over_offsets': float(np.std(post_dw)),
            'dwell_post_burn_in_excluded_MEDIAN': float(np.median(be_dw)),
            'autocorr1_pre': pre_ac, 'autocorr1_post_MEDIAN_over_offsets': float(np.median(post_ac)),
            'marginals_preserved_exactly': marg_ok, 'per_offset': per_offset,
            'conservative_direction': (
                'dwell is PRESERVED (median) or INFLATED -- NEVER shortened: M3 block-shuffle collapses '
                'dwell (train 120.9->33.5, val 30.2->18.0) while the circular shift holds it (val median '
                '29.1 = the single wrap seam; the train median differs from pre ONLY via the burn-in '
                'filled-0 block rotating into the measurement window -- the burn_in_excluded median equals '
                'pre exactly). Offsets span many dwells (offset_in_dwell_units), so alignment with market '
                'state is destroyed. M3b PRIMARY label is safe.'),
            'seam_note': 'one wrap-point discontinuity per period is expected'}

    # ---- (R10/R11) high-uncertainty week subsets (max_k p_k < 0.9): any-day + decision-day ----
    unc = {'criterion': f'max_k p_k < {UNC} (Rev 3.4 §6.2 probe go-gate)', 'DESCRIPTIVE_ONLY': True,
           'train': {}, 'val': {}}
    unc_day = maxp < UNC
    for per, mm in masks.items():
        wk = period_weeks(panel, per); n = len(wk)
        anyday = np.array([bool(unc_day[w].any()) for w in wk])
        decday = np.array([bool(unc_day[w[0]]) for w in wk])
        dec0 = np.array([w[0] for w in wk], int)
        unc[per] = {
            'n_weeks': n,
            'anyday': {'n': int(anyday.sum()), 'share': float(anyday.mean()),
                       'episodes': episodes(dec0[anyday]),
                       'weeks': [str(grid[dec0[i]].date()) for i in np.where(anyday)[0]]},
            'decisionday': {'n': int(decday.sum()), 'share': float(decday.mean()),
                            'episodes': episodes(dec0[decday]),
                            'weeks': [str(grid[dec0[i]].date()) for i in np.where(decday)[0]]}}

    art = {
        'artifact': 'Rev 3.6a frozen evaluation constants (R1 + R3-spec + R6-R11 + R13 M3b + R15 M3-relabel)',
        'date': '2026-07-27', 'baseline_commit': 'ce3d165', 'engine': 'slv1',
        'train_window': [str(TRAIN_START.date()), str(TRAIN_END.date())],
        'val_window': [str(VAL_START.date()), str(VAL_END.date())],
        'D_FREEZE_conditions': {
            '1_in_place_re_freeze': 'in-place re-freeze; the new full-file md5 SUPERSEDES the prior '
                                    '(af4ce872 -> 4312b93e [R13/R15] -> this artifact)',
            '2_single_combined_commit': 'R13 + R15 committed together (2fa61f1); this re-freeze is its own commit',
            '3_md5_logged': 'the new full-file md5 + constants_only_md5 are logged in outputs/run_log_fp1.md '
                            '(all four fields: prior md5, new md5, constants_only_md5, condition-4 status)',
            '4_LAST_re_freeze_before_pilot': 'THIS IS THE LAST re-freeze before the 3-seed TRAIN-ONLY pilot. '
                                             'ANY further re-freeze REQUIRES operator sign-off, logged as a '
                                             'deviation in run_log_fp1.md. The freeze is now CLOSED.'},
        'R1a_R6_entropy': {'threshold': 0.01, 'train_p75_decision': p75_tr,
                           'DEGENERACY_TRIGGERED': degeneracy,
                           'consequence': 'subset test VOID (one-hotness); continuous D_t=b0+b1*H_t still runs',
                           'distribution': entropy},
        'R1b_R7_panelC': {'target_vol_train_daily_ddof1': target_vol,
                          'target_definition': 'EW-sleeve book (1/6 per sleeve, EW-within, L=1) TRAIN daily log-ret std',
                          'rule_CAPPED': 'scale_arm = min(1.0, target_vol / arm_train_daily_vol)  [R7: cap at 1 -- a '
                                         'scale>1 would reintroduce borrowing the cap-1 design removes]',
                          'report_required': 'arms hitting the cap; each arm raw (uncapped) factor; realized post-scaling val vol'},
        'R1c_R9_M3': m3,
        'R13_M3b': m3b,
        'R1d_R8_M5': m5,
        'R10_R11_high_uncertainty_weeks': unc,
        'R3spec_familyB': {'H0': '(arm - Panel-A-primary) Calmar difference = 0', 'sided': 'two-sided',
                           'multiplicity': 'Holm across the 2 Family-B tests {hard,soft}',
                           'co_criterion': 'CVaR-5% favorable direction (NOT a third test)',
                           'seed_aggregation': 'MEDIAN across resampled seeds (matches median-seed headline)',
                           'bootstrap': 'outer seed-resample arm-only; inner block E[len]=21td applied jointly to '
                                        'arm+benchmark (shared blocks); recompute Calmar+CVaR on full resampled paths per draw'},
        'R12_placebo_generator': {
            'rule': 'WITHIN-period block shuffle (src.rl.panel._block_permutation_within) -- the placebo regime '
                    'channel is shuffled within train/val/test SEPARATELY, never across; eliminates the ~23% '
                    'test-origin token bleed of the prior global _block_permutation',
            'applies_to': ['sweep-time placebo generator (build_sleeve_panel + build_master_panel)', 'M3 inference ablation'],
            'prior_global_shuffle_test_token_share_train': 0.233},
        'OBS_INV_bundles': {
            'framing': 'soft-hard is a contrast of INFORMATION BUNDLES (enumerate verbatim), NOT "probabilities vs labels"',
            'soft': ['9 posterior dims (calibrated fc/t1/t2)', 'entropy', 'norm_||dp||_1', 'sigma_mix'],
            'hard': ['9 one-hot dims (fc/t1/t2)', 'switch_flag', 'sigma_argmax'],
            'actor_params': {'none': 149774, 'macro_raw': 151822, 'hard': 155406, 'soft': 155918},
            'max_capacity_delta': 6144},
        'documented_limitations': {
            'entropy_regime_shift': 'H>0.01 decision-days = train 6.4% vs val 23.6% -- the continuous D_t '
                                    'identification set is larger in val; always report beta1 with its effective episode count'},
    }
    # constants_only_md5: hash of the substantive constants EXCLUDING volatile metadata ('date' + this field)
    # -> stable across cosmetic (date-only) re-freezes; changes only when an actual constant value changes.
    _co = {k: v for k, v in art.items() if k != 'date'}
    art['constants_only_md5'] = hashlib.md5(json.dumps(_co, sort_keys=True, default=str).encode()).hexdigest()
    tmp = OUT + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(art, f, indent=2)
    os.replace(tmp, OUT)
    md5 = hashlib.md5(open(OUT, 'rb').read()).hexdigest()
    print(f"wrote {OUT}  md5={md5}  constants_only_md5={art['constants_only_md5']}")
    print(f"R1a/R6: train p75(H)={p75_tr:.6f} -> DEGENERACY {'TRIGGERED' if degeneracy else 'no'}; "
          f"train frac H>0.01={entropy['train']['frac_decision_days']['gt_0.01']:.4f} "
          f"(val {entropy['val']['frac_decision_days']['gt_0.01']:.4f})")
    print(f"R1b/R7: target_vol={target_vol:.6f}; rule = min(1.0, target/arm_train_vol)")
    print(f"R8: M5b modal state={modal} (freqs {[round(x,3) for x in freqs]})")
    for per in ('train', 'val'):
        pc = m3['persistence_check'][per]
        print(f"R9-spec {per}: dwell {pc['dwell_pre_mean']:.1f} -> {pc['dwell_post_mean_over_seeds']:.1f}"
              f"+-{pc['dwell_post_std_over_seeds']:.1f} over {len(M3_SEEDS)} seeds; "
              f"marginals_exact={pc['marginals_preserved_exactly']}")
        pb = m3b['persistence_check'][per]
        print(f"R13 M3b {per}: dwell pre {pb['dwell_pre_mean']:.1f} -> MEDIAN {pb['dwell_post_MEDIAN_over_offsets']:.1f} "
              f"(mean {pb['dwell_post_mean_over_offsets']:.1f}+-{pb['dwell_post_std_over_offsets']:.1f}; "
              f"burn_in_excl {pb['dwell_post_burn_in_excluded_MEDIAN']:.1f}) over {m3b['n_offsets']} offsets; "
              f"ac1 {pb['autocorr1_pre']:.3f}->{pb['autocorr1_post_MEDIAN_over_offsets']:.3f}; "
              f"marginals_exact={pb['marginals_preserved_exactly']}")
        u = unc[per]
        print(f"R10/R11 {per}: any-day {u['anyday']['n']}/{u['n_weeks']} ({u['anyday']['episodes']} eps); "
              f"decision-day {u['decisionday']['n']}/{u['n_weeks']} ({u['decisionday']['episodes']} eps)")


if __name__ == '__main__':
    main()
