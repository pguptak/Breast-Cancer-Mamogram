# TODO.md
_Last updated: 2026-07-13_

## Immediate

- [x] **Soft-computing hyperparameter search** — DONE (quick mode, PSO+ACO+GA, 12 trials)
  - Results: `VIT_SOFT_OPT_SEARCH/metaheuristic_runs/20260710_041618/optimization_summary.json`
  - Winner: ACO trial 8, val F1=0.390 (quick proxy — not comparable to full training)
  - Canvas: `soft-computing-opt-results.canvas.tsx`
- [x] **Test VIT_New16_2** — DONE (Jul 9, 2026), test acc 47.19% soft-norm, AUC 0.755
- [ ] **ACO full train** — START THIS NEXT
  - Command: `& "C:\Users\devansh\anaconda3\envs\test\python.exe" -u "c:\Documents\Research\Cancer2\training py\train_vit_soft_computing_opt.py" --full-train --aco-best`
  - Output: `VIT_ALL\VIT_ACO_OPT`
  - Was started Jul 11 but killed at epoch 1 — needs clean restart
  - Goal: beat VIT_New16 val 57.42% to confirm ACO params are real improvement
- [ ] **Update GitHub** — push `docs/`, `scripts/`, canvases, result JSONs
- [ ] **Align Config data_dir** — decide OG2 vs ORIGINAL_IMAGES for any New17 run
  - ACO full train currently uses OG2 (same as New16_2) — not directly comparable to New16 (ORIGINAL_IMAGES)

## VIT_New17 Candidates (prioritised after code review)

### Priority 1 — Adopt Soft Routing in Training Script ⭐⭐⭐⭐⭐
- [x] **Updated `train_vit_balanced_partial.py` to use normalized soft routing in `validate()`**
  - Bugs fixed: double softmax + unnormalized formula (see B11, B12)
  - Validation now tracks flat / hard / soft-norm concurrently
  - Checkpointing now uses soft-norm F1 as the metric

### Priority 2 — Patient-level Split ⭐⭐⭐⭐
- [ ] **Patient-level train/val split**
  - Current split is file-level; multiple images from same patient may appear in both sets
  - True patient-level split requires CBIS-DDSM metadata CSVs (available in FILES8/)
  - This won't necessarily improve accuracy — may reduce it — but is scientifically required
    for a Q1 paper and eliminates the main methodological limitation

### Priority 3 — Longer Phase 2 ⭐⭐⭐
- [ ] **Increase `phase2_epochs` from 150 → 200**
  - VIT_New16 (ORIGINAL_IMAGES) best at epoch 127; VIT_New16_2 (OG2) best at epoch 171 — may not have plateaued
  - Low risk, costs ~1 extra hour of training

### Lower Priority (after above)
- [ ] **Re-run VIT_New15 cleanly** — only if clean data point needed for paper
- [ ] **EMA (Exponential Moving Average)** — potential +0.5%, low risk
- [ ] **Grayscale patch embedding** — modify ViT input from 3-ch RGB to 1-ch average

## Longer Term

- [ ] **Patient-level train/test split**
  - Current split is file-level (may still have mild leakage if multiple images/patient)
  - True patient-level split requires CBIS-DDSM metadata

- [ ] **Journal submission prep**
  - Hyperparameters already logged in `Config` class (designed for reproducibility)
  - Need: ablation table, statistical significance, confusion matrix figures

- [ ] **Grad-CAM / attention visualisation**
  - Show what regions the model attends to for clinical interpretability

## Completed
- [x] Switch to ORIGINAL_IMAGES (New14) — halved val→test gap
- [x] Phase 1 checkpoint reload fix (New15+)
- [x] 3-block sweet spot found (New16) — 57.42% val, 15.75 pp gap
- [x] Paper tables generated (`docs/PAPER_TABLES.md`, `.pdf`, `scripts/generate_paper_tables.py`)
- [x] Pipeline diagrams verified vs script (`docs/diagrams/`, `scripts/generate_pipeline_diagrams.py`)
- [x] VIT_New16_2 training complete on OG2 (Jul 9, 2026) — val 56.06%, epoch 171
- [x] VIT_New16_2 tested — test acc 47.19% soft-norm, AUC 0.755 (Jul 9, 2026)
- [x] All Unicode/encoding bugs fixed
- [x] Timestamped test output folders
- [x] PROJECT_CONTEXT.md and docs/ created
- [x] Rigorous code audit of inference pipeline (found B11 double-softmax, B12 unnormalized formula)
- [x] Full 4-method ablation across New14 / New15 / New16 checkpoints
- [x] Normalized soft routing adopted as primary inference method in both scripts
- [x] Binary head margin/uncertainty analysis — `analyze_routing_confidence.py`
- [x] Routing comparison and mechanism canvases created
- [x] Grad-CAM on test set — 1,407 overlays in `HEATMAP/GRADCAM_VIT_New16/test_overlays/{class}/`
  - WARNING: `HEATMAP_TEST/Overlay/` was overwritten in an earlier run — original overlays lost
- [x] Soft-computing opt (quick mode) — PSO+ACO+GA, 12 trials, ACO wins (F1=0.390)
  - Scripts: `scripts/soft_computing_metaheuristics.py`, `scripts/run_soft_computing_optimization.py`, `training py/train_vit_soft_computing_opt.py`
  - `train_vit_soft_computing_opt.py` now also supports `--full-train --aco-best` flag
- [x] Canvas created for soft-computing results (`soft-computing-opt-results.canvas.tsx`)
