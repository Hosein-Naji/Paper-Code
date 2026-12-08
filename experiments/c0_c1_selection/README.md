# C0/C1 validation-only experiment

This namespace is deliberately separate from the frozen four-cell experiment. It reads only
the existing `four_cell_v2` training and validation partitions and refuses to evaluate any date
after 2018-12-31.

Run from the repository root:

```powershell
python experiments/c0_c1_selection/run_validation.py
python experiments/c0_c1_selection/test_validation.py
```

Outputs are written under `outputs/c0_c1_selection/`. No frozen configuration, artifact,
checkpoint, paper file, or existing result is modified.
