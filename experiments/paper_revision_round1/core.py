from __future__ import annotations
import hashlib, json, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/paper_revision_round1_20261002'
HIST = ROOT / 'outputs/final_methodology_run'
SEEDS = (11, 23, 47, 59, 71)
CELLS = ('R0', 'R1', 'RX0', 'RX1')
ENSEMBLE = (80000, 90000, 100000)

def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False, default=str) + '\n', encoding='utf-8')
    os.replace(temp, path)

def load_historical():
    # Do not call legacy build_stage1_from_model, even with write=False.
    import numpy as np
    import pandas as pd
    from experiments.final_methodology_run.data_stage1 import load_data, load_model, weekly_sum
    data = load_data(write_provenance=False)
    signals = pd.read_parquet(HIST / 'stage1/stage1_signals.parquet')
    B = pd.read_parquet(HIST / 'stage1/base_B_standardized.parquet').to_numpy(np.float32)
    model, arrays = load_model(HIST / 'stage1/stage1_model.npz')
    meta = json.loads((HIST / 'stage1/stage1_complete.json').read_text(encoding='utf-8'))
    variance = weekly_sum(data['factors'].market_excess_return.pow(2)).reindex(pd.DatetimeIndex(signals.signal_date)).to_numpy()
    stage = dict(signals=signals, B=B, p=signals[['p_low','p_high']].to_numpy(), z=signals.z_t.to_numpy(), zstd=signals.z_standardized.to_numpy(np.float32), meta=meta, arrays=arrays, weekly_variance=variance)
    return data, stage
