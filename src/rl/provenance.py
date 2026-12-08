"""Rev 3.6a Phase 0.2 (D-R14 option a) -- FAIL-CLOSED launch provenance.

Root cause of the R1-w saga: a misconfigured launch could proceed silently because no artifact captured
the EFFECTIVE config. Phase 0.2 emits resolved_config.json at every launch and HARD-FAILS (SystemExit)
BEFORE any training on: arm-count / data-hash / sleeve L_max / stale-source / per-arm panel-hash
(BC == training, R14) / obs-dim (28/32/39/40) mismatch. Nothing here reads the test window.

Wiring (the remaining step): run_bc.py records each arm's panel_hash + obs_dim; run_sweep.py/train.py
re-derive them at launch, assert equality via the helpers below, then emit resolved_config.json.

The three D-R14 conditions (analyze-chat) AND the rider task both apply and are implemented here:
  (1) panel hash at BC generation      -> arm_panel_hash(bc_panel)
  (2) panel hash at training launch    -> arm_panel_hash(train_panel)
  (3) bit-identical assert, recorded in resolved_config.json, fail-closed at startup
                                       -> assert_panel_hash_match(...) + emit_resolved_config(...)
Per-arm scoping (placebo arms build a different, shuffled panel -> a legitimately different hash) and
the obs-dim assertion are the substance flagged as missing.
"""
import hashlib
import json
import os

from src.rl.panel import panel_hash

# Frozen expected obs dims per arm -- VERIFIED against src/rl/sleeve_env.py:71-72
# (obs_dim = 28 base + regime_extra {soft: 12, hard: 11, none: 0, macro_raw: 4}).
EXPECTED_OBS_DIM = {'none': 28, 'macro_raw': 32, 'hard': 39, 'soft': 40}

# Panel placebo setting per arm: real arms build placebo=None; the two placebo arms build the shuffled
# panel. Placebo arms reuse the base arm's obs shape (placebo_soft ~ soft, placebo_hard ~ hard).
ARM_PLACEBO = {'none': None, 'macro_raw': None, 'hard': None, 'soft': None,
               'placebo_soft': 'soft', 'placebo_hard': 'hard'}

# WO-1 addendum item 2: the sleeve real-arm set is the FROZEN source of expected_arm_count -- NOT derived
# from the launch invocation it validates. The main sleeve sweep launches exactly these 4; each placebo = 1.
SLEEVE_REAL_ARMS = ('soft', 'hard', 'none', 'macro_raw')

# §8: Rev 3.6 SAC training constants that MUST be explicitly resolved (CLI) for the sleeve arm. Their shared
# config.yaml defaults are LEGACY values that DIFFER (fixed_alpha 0.1, alpha_mode auto, log_std 0.0), so
# inheriting them silently is the R1-w failure shape -> fail-closed.
REV36_SLEEVE_CONSTANTS = {'fixed_alpha': 0.003, 'alpha_mode': 'fixed',
                          'log_std_max_score': -1.0, 'log_std_max_lev': -1.0}


def _base_arm(arm):
    return {'placebo_soft': 'soft', 'placebo_hard': 'hard'}.get(arm, arm)


class FailClosed(SystemExit):
    """Raised (a SystemExit subclass) on any provenance mismatch -- a launch MUST NOT proceed past it."""


def _fail(msg):
    raise FailClosed(f"[Phase 0.2 FAIL-CLOSED] {msg}")


def expected_obs_dim(arm):
    d = EXPECTED_OBS_DIM.get(_base_arm(arm))
    if d is None:
        _fail(f"unknown arm {arm!r} (no expected obs dim)")
    return d


def assert_obs_dim(arm, actual_obs_dim):
    """Hard-fail if the built env's obs dim for `arm` != the frozen expected (28/32/39/40)."""
    exp = expected_obs_dim(arm)
    if int(actual_obs_dim) != exp:
        _fail(f"obs-dim: arm={arm} expected {exp} got {actual_obs_dim} (sleeve_env.py:71-72)")
    return True


def arm_panel_hash(panel):
    """R14 per-arm panel fingerprint. The panel is already built per arm (placebo arms differ), so this
    hashes the full built panel -- the BC vs training comparison is done per arm by the caller."""
    return panel_hash(panel)


def assert_panel_hash_match(arm, bc_hash, train_hash):
    """R14 pilot-blocker invariant: BC-generation panel hash MUST equal the training-launch panel hash."""
    if bc_hash != train_hash:
        _fail(f"panel-hash: arm={arm} BC={bc_hash[:12]} != TRAIN={train_hash[:12]} "
              f"(BC and training used DIFFERENT panels)")
    return True


def assert_sleeve_l_max(actual, expected=1.0):
    """D-cap: the SLEEVE arm cap must equal `expected` (Rev 3.6 = 1.0). The global LEVERAGE_MAX (3.0,
    frozen legacy) is a SEPARATE constant and is intentionally NOT checked here."""
    if float(actual) != float(expected):
        _fail(f"sleeve_leverage_max: expected {expected} got {actual}")
    return True


def assert_arm_count(arms, expected):
    if len(arms) != expected:
        _fail(f"arm-count: expected {expected} got {len(arms)} ({list(arms)})")
    return True


def assert_bc_panel_hash(arm, bc_metric_path, train_hash, allow_missing=False):
    """R14 (WO-1 addendum): load the BC panel hash from bc_metric.json and assert it equals train_hash.
    A MISSING file or a MISSING/empty panel_hash is FAIL-CLOSED by default -- `allow_missing=True` (the
    --allow-missing-bc-hash opt-in) is the ONLY way to permit it, and the pilot/sweep must never pass it.
    Returns the bc hash on match, or None when allowed-missing."""
    if not os.path.exists(bc_metric_path):
        if allow_missing:
            return None
        _fail(f"panel-hash: arm={arm} bc_metric.json MISSING at {bc_metric_path} "
              f"(run WO-5 BC re-gen, or pass --allow-missing-bc-hash to override)")
    bch = json.load(open(bc_metric_path)).get('panel_hash')
    if not bch:
        if allow_missing:
            return None
        _fail(f"panel-hash: arm={arm} bc_metric.json has NO panel_hash field "
              f"(re-run WO-5 BC re-gen, or pass --allow-missing-bc-hash to override)")
    assert_panel_hash_match(arm, bch, train_hash)
    return bch


_TEXT_EXT = ('.yaml', '.yml', '.json', '.csv', '.txt', '.md', '.py')


def manifest_md5(path):
    """WO-3/§4 fix: LF-normalized md5 for TEXT files (strip CR before hashing -> checkout- and
    platform-stable, immune to git autocrlf), raw md5 for binary (parquet/xlsx). A git-checkout
    line-ending renormalization no longer trips the manifest."""
    data = open(path, 'rb').read()
    if path.lower().endswith(_TEXT_EXT):
        data = data.replace(b'\r\n', b'\n').replace(b'\r', b'\n')
    return hashlib.md5(data).hexdigest()


def check_data_manifest(manifest_path='config/data_manifest_rev36a.json'):
    """Recompute the LF-normalized md5 (text) / raw md5 (binary) of every manifest file; hard-fail on any
    drift (stale-source / data-hash). Standing rule: a mismatch is ALWAYS a stop-and-report -- refreshing
    the manifest is permitted only when semantic equivalence is independently proven and logged."""
    with open(manifest_path) as f:
        man = json.load(f)
    bad = []
    for p, e in man['files'].items():
        if not os.path.exists(p):
            bad.append(f"{p}: MISSING")
            continue
        cur = manifest_md5(p)
        if cur != e['md5']:
            bad.append(f"{p}: {cur[:8]} != manifest {e['md5'][:8]}")
    if bad:
        _fail("data-manifest drift:\n  " + "\n  ".join(bad))
    return True


def resolve_training_params(cli, config_defaults, arm):
    """WO-1 addendum item 1 + §8: resolve EVERY listed training param to {value, source} (source in
    cli | config.yaml | code_default) so NONE is ever absent from resolved_config.json even when its flag
    is omitted. For the SLEEVE arm, FAIL-CLOSED (§8) if any Rev-3.6 constant would be INHERITED from a
    shared legacy config.yaml default rather than explicitly resolved via CLI.
    cli = {param: cli_value_or_None}; config_defaults = {param: (default_value, 'config.yaml'|'code_default')}."""
    def _j(x):
        return x if (isinstance(x, str) or x is None) else float(x)
    out = {}
    for p, (dv, dsrc) in config_defaults.items():
        cval = cli.get(p)
        out[p] = ({'value': _j(cval), 'source': 'cli'} if cval is not None
                  else {'value': _j(dv), 'source': dsrc})
    if arm == 'sleeves':
        bad = [p for p in REV36_SLEEVE_CONSTANTS if out.get(p, {}).get('source') != 'cli']
        if bad:
            det = "; ".join(f"{p}={out[p]['value']} from '{out[p]['source']}' (need CLI ->{REV36_SLEEVE_CONSTANTS[p]})"
                            for p in bad)
            _fail(f"§8 inherited-legacy-default: Rev 3.6 sleeve constant(s) not explicitly resolved -- {det}")
    return out


def build_resolved_config(*, arm, effective_params, panel, obs_dim, launch_command,
                          commit=None, manifest_path='config/data_manifest_rev36a.json', extra=None):
    """Assemble the effective-config provenance record emitted at every launch. Persists EVERY
    high-impact param (incl. defaulted ones such as r1_oversample), the per-arm panel hash + obs dim,
    the folded data manifest, the commit, and the exact launch command."""
    man = None
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            man = json.load(f)
    rc = {
        'schema': 'resolved_config/rev36a', 'arm': arm, 'commit': commit,
        'launch_command': launch_command, 'effective_params': dict(effective_params),
        'panel_hash': arm_panel_hash(panel), 'obs_dim': int(obs_dim),
        'expected_obs_dim': expected_obs_dim(arm), 'arm_placebo': ARM_PLACEBO.get(arm),
        'data_manifest': man,
    }
    if extra:
        rc.update(extra)
    return rc


def emit_resolved_config(rc, out_path):
    """Atomically write resolved_config.json (temp -> rename)."""
    tmp = out_path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(rc, f, indent=2, default=str)
    os.replace(tmp, out_path)
    return out_path
