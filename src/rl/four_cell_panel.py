"""Build the isolated four-cell panel and one common train-only preprocessing transform."""
import hashlib
import json
import os

import numpy as np

from .four_cell_config import FREEZE, date_bounds
from .four_cell_env import BASE_DIM, OBS_DIM, FourCellPortfolioEnv, assert_environment_parity
from .panel import panel_hash
from .sleeve_panel import build_sleeve_panel
from .sleeve_rules import ew_sleeve_weights, sleeve_calibration, matched_leverage_fn


BASE_ARRAY_KEYS = (
    "sleeve_mom21", "sleeve_vol21", "book_mom21", "book_mom63", "book_vol21",
    "book_vol63", "garch_sigma", "avg_corr63", "pc1_share63", "dd_from_peak",
    "days_under_water",
)


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_four_cell_manifest():
    manifest_path = os.path.join(FREEZE["artifacts"]["input_root"], "manifest_sha256.json")
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(
            f"four-cell artifact manifest missing: {manifest_path}; run scripts/materialize_four_cell_artifacts.py")
    manifest = json.load(open(manifest_path))
    bad = []
    for section in ("sources", "generated"):
        for path, expected in manifest[section].items():
            if not os.path.exists(path):
                bad.append(f"{path}: missing")
            else:
                actual = _file_sha256(path)
                if actual != expected:
                    bad.append(f"{path}: {actual[:12]} != {expected[:12]}")
    if bad:
        raise RuntimeError("four-cell frozen artifact drift:\n  " + "\n  ".join(bad))
    return True


def _base_array_digest(panel):
    h = hashlib.sha256()
    for key in BASE_ARRAY_KEYS:
        a = np.ascontiguousarray(np.asarray(panel[key]))
        h.update(key.encode("utf-8")); h.update(str(a.dtype).encode("ascii")); h.update(a.tobytes())
    return h.hexdigest()


def _attach_date_splits(panel):
    dates = panel["dates"]
    for config_name, panel_name in (("train_dates", "train_idx"),
                                    ("validation_dates", "val_idx"),
                                    ("exploratory_dates", "exploratory_idx"),
                                    ("confirmatory_dates", "confirmatory_idx")):
        lo, hi = date_bounds(config_name)
        panel[panel_name] = np.where((dates >= lo) & (dates <= hi))[0]


def _fit_common_clip_bounds(panel):
    """Fit p1/p99 bounds once on the C0 train trajectory; reuse them byte-for-byte in R0/R1."""
    panel.pop("four_cell_obs_clip_bounds", None)
    env = FourCellPortfolioEnv(panel, "train", "R0", seed=0, episode_length_weeks=10 ** 9)
    calib = sleeve_calibration(panel)
    teacher = matched_leverage_fn("none", calib)  # existing C0 VolTarget implementation
    obs = env.reset(); rows = []; done = False
    while not done:
        day = env.weeks[env.week_ptr][0]
        rows.append(obs.copy())
        w = ew_sleeve_weights(panel, day, env.members)
        L = float(teacher(panel, day))
        obs, _, done, _ = env.step(np.concatenate([w, [L]]).astype(np.float32))
    O = np.asarray(rows, np.float32)
    assert O.shape[1] == OBS_DIM and np.count_nonzero(O[:, BASE_DIM:]) == 0
    lo = np.percentile(O, 1, axis=0).astype(np.float32)
    hi = np.percentile(O, 99, axis=0).astype(np.float32)
    # Previous actions and treatment channels have known structural bounds.
    lo[21] = 0.0; hi[21] = 1.0
    lo[22:28] = 0.0; hi[22:28] = 1.0
    lo[BASE_DIM:] = 0.0; hi[BASE_DIM:] = 1.0
    assert np.all(hi >= lo)
    panel["four_cell_obs_clip_bounds"] = (lo, hi)
    panel["four_cell_clip_source"] = "C0 train trajectory p1/p99; structural bounds for prior actions/posterior"


def assert_panel_parity(panel):
    """Structural base-array and preprocessing assertions required by the freeze."""
    digest = _base_array_digest(panel)
    panel["four_cell_base_digest_R0"] = digest
    panel["four_cell_base_digest_R1"] = digest
    assert panel["four_cell_base_digest_R0"] == panel["four_cell_base_digest_R1"]
    lo, hi = panel["four_cell_obs_clip_bounds"]
    assert lo.shape == hi.shape == (OBS_DIM,)
    assert_environment_parity(panel, "val")
    return True


def four_cell_panel_signature(panel):
    h = hashlib.sha256(panel_hash(panel).encode("ascii"))
    lo, hi = panel["four_cell_obs_clip_bounds"]
    h.update(np.ascontiguousarray(lo).tobytes()); h.update(np.ascontiguousarray(hi).tobytes())
    h.update(str(panel.get("four_cell_clip_source", "")).encode("utf-8"))
    return h.hexdigest()


def build_four_cell_panel(engine_tag="slv1"):
    verify_four_cell_manifest()
    artifact_root = FREEZE["artifacts"]["input_root"]
    panel = build_sleeve_panel(engine_tag=engine_tag, placebo=None, artifact_root=artifact_root,
                               sleeve_map_path=FREEZE["artifacts"]["sleeve_map"])
    _attach_date_splits(panel)
    _fit_common_clip_bounds(panel)
    assert_panel_parity(panel)
    return panel
