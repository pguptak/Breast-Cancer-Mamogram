# Soft-Computing Hyperparameter Optimization

_Last updated: 2026-07-10_

## Overview

Metaheuristic search over ViT dual-head training hyperparameters using shortened fitness evaluations.

| Item | Path |
|---|---|
| Training copy (search fitness) | `training py/train_vit_soft_computing_opt.py` |
| Metaheuristic algorithms | `scripts/soft_computing_metaheuristics.py` |
| Runner (progress bar + metrics) | `scripts/run_soft_computing_optimization.py` |
| Results | `VIT_SOFT_OPT_SEARCH/metaheuristic_runs/<run_id>/` |

## Algorithms

1. **PSO** — Particle Swarm Optimization  
2. **ACO** — Ant Colony Optimization (ACOR-style continuous)  
3. **GA** — Genetic Algorithm  
4. **GWO** — Grey Wolf Optimizer  
5. **Firefly** — Firefly Algorithm  

## Search space (5 dimensions)

| Parameter | Range | Scale |
|---|---|---|
| `phase1_lr` | 1e-5 – 1e-4 | log |
| `phase2_lr` | 5e-6 – 5e-5 | log |
| `weight_decay` | 0.02 – 0.08 | linear |
| `dropout` | 0.35 – 0.50 | linear |
| `focal_gamma` | 1.5 – 3.0 | linear |

Binary loss weight is derived from dropout: `0.25 + 0.2 * (dropout - 0.35) / 0.15`.

## Fitness function

Each candidate hyperparameter vector runs a **shortened** two-phase ViT train on `Dataset/OG2`:

- Phase 1: 4 epochs (head only)  
- Phase 2: 6 epochs (partial fine-tune, blocks 9–11)  
- Train subset: 1200 images (quick mode)  
- Metric: **validation weighted F1** (maximize)  

Full training (`--no-quick`) uses the original 50+150 epoch budget.

## Run commands

```powershell
# Small clean batch (recommended first)
conda run -n test python scripts/run_soft_computing_optimization.py --pop 2 --iter 1 --algorithms PSO ACO GA

# All 5 algorithms, default budget
conda run -n test python scripts/run_soft_computing_optimization.py

# Full-epoch fitness (slow — overnight)
conda run -n test python scripts/run_soft_computing_optimization.py --no-quick --pop 3 --iter 2
```

## Output files (per run)

| File | Contents |
|---|---|
| `optimization_summary.json` | Rankings, best params, full trial list |
| `all_trials.csv` | Flat CSV of every trial metric |
| `trial_log.jsonl` | One JSON object per trial |
| `../trial_XXXX/trial_result.json` | Per-trial hyperparams + val F1/acc/prec/recall |

## Completed runs

### Run 20260710_041618 (MAIN — Jul 10, 2026)
- Algorithms: PSO, ACO, GA — pop=2, iter=1, quick mode
- 12 trials total (~7 hours)
- **Winner: ACO trial 8 — val F1 0.3902**
- Best hyperparams:
  - phase1_lr: 3.13e-5
  - phase2_lr: 5.0e-5
  - weight_decay: 0.0657
  - dropout: 0.355
  - focal_gamma: 1.665
  - loss_weights: [0.6, 0.257, 0.05]
- Results: `VIT_SOFT_OPT_SEARCH/metaheuristic_runs/20260710_041618/optimization_summary.json`
- Canvas: `C:\Users\devansh\.cursor\projects\c-Documents-Research-Cancer2\canvases\soft-computing-opt-results.canvas.tsx`

### Run 20260710_034523 (PSO smoke test)
- PSO only, 4 trials — best F1 0.3849

## Known Issues
- **GWO crashes at pop_size < 3** — `IndexError: index 2 is out of bounds` in `run_gwo()` line 148
  - Fix: always pass `--pop 3` minimum when including GWO or Firefly
- **Firefly never ran** in the main run (GWO crashed first, killing the batch)
- `_SEARCH_QUIET` is a global — not thread-safe, sequential use only

## Next step: ACO full train (PENDING)

The `--aco-best` flag was added to `train_vit_soft_computing_opt.py`. It reads the winning
hyperparams from `optimization_summary.json` and applies them before calling `main()`.

```powershell
& "C:\Users\devansh\anaconda3\envs\test\python.exe" -u "c:\Documents\Research\Cancer2\training py\train_vit_soft_computing_opt.py" --full-train --aco-best
```

Output: `c:\Documents\Research\Cancer2\VIT_ALL\VIT_ACO_OPT`

**This run was started Jul 11 2026 but killed at Phase 1 epoch 1. Needs clean restart.**

Compare result val acc vs VIT_New16 baseline (57.42% val, OG2 data).
If ACO val < 57%, the quick-mode search did not find a real improvement — document it for the paper anyway.
