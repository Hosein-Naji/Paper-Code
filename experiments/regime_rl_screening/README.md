# Regime/RL screening

This isolated experiment corrects the conventional allocator and prepares the five-cell RL
screen without opening any post-2018 data. The conventional runner is safe to execute. The RL
runner must only be launched by the user after reviewing the preparation report.

Conventional analysis and non-RL tests:

```powershell
python experiments/regime_rl_screening/run_conventional.py
python experiments/regime_rl_screening/test_conventional.py
python experiments/regime_rl_screening/static_check_rl.py
```

The static RL check parses source text and configuration only. It deliberately does not import
the RL runner, environment, actor, SAC implementation, or Torch.
