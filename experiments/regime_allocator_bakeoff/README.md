# Regime allocator bake-off

This directory contains the isolated, validation-only regime and conventional allocation
experiment requested on 2026-09-04. It does not import or overwrite prior experiment outputs.

Run in order:

```powershell
python experiments/regime_allocator_bakeoff/acquire_vustx.py
python experiments/regime_allocator_bakeoff/run_bakeoff.py
python experiments/regime_allocator_bakeoff/test_bakeoff.py
```

Every executable applies a hard date ceiling of 2018-12-31. The acquisition script requests
only VUSTX history needed to establish the 1991-2018 return series and writes exclusively under
`artifacts/regime_allocator_bakeoff/`.

