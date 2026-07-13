# PROJECT_CONTEXT.md
_Last updated: 2026-07-09_

## Project Goal
Multi-class mammography classification using Vision Transformer (ViT).

**4 classes:** Benign_calcified · Benign_mass · Malignant_calcified · Malignant_mass  
**Secondary task:** Hierarchical benign/malignant routing via a binary head  
**Dataset:** CBIS-DDSM  
**Target use:** Q1 journal submission

## Repository
- **Local:** `c:\Documents\Research\Cancer2`
- **GitHub:** `https://github.com/pguptak/Breast-Cancer-Mamogram/tree/main_2`
- Large files (models, datasets, result folders) excluded via `.gitignore`

## Current Progress

All test accuracies use **normalized soft routing** (default since Jul 2026).

| Model | Val Acc | Train→Val Gap | Val AUC | Test Acc (soft-norm) | Val→Test Gap | Status |
|-------|---------|---------------|---------|----------------------|--------------|--------|
| VIT_New13_2 | 69.6% | ~21 pp | ~0.90 | 48.6% | ~21 pp | Done (augmented data — deprecated) |
| VIT_New14 | 58.1% | 21.4 pp | 0.743 | 46.91% | 11.19 pp | Done |
| VIT_New15 | ~54.2% | ~10.8 pp | ~0.686* | 43.57% | — | Done (final eval corrupted*) |
| **VIT_New16** | **57.42%** | **15.75 pp** | **0.750** | **47.48%** | **9.94 pp** | Done — paper best (ORIGINAL_IMAGES) |
| VIT_New16_2 | 56.06% | 22.0 pp | — | — | — | Done (OG2 subset, Jul 9) — test pending |

**VIT_New16_2** (`VIT_New16_2/reports/summary_report.txt`): trained on `Dataset/OG2` (N=5,151; train 4,120 / val 1,031). Best epoch 171, val F1 0.5655. Config in script currently points here — not comparable to VIT_New16 without re-testing on `Test_IMAGES`.

*New15 final eval ran on wrong checkpoint (parallel process collision). Training log peak F1=0.5423 is reliable. Test acc 43.57% is from correct soft-norm inference on the Phase-1-only checkpoint.

## Folder Structure
```
Cancer2/
├── training py/
│   └── train_vit_balanced_partial.py   ← main training script
├── test_vit_dual_head.py               ← test set evaluation
├── Dataset/
│   ├── ORIGINAL_IMAGES/{class}/        ← paper models New14–16 (5,727 images)
│   ├── OG2/{class}/                    ← current Config.data_dir (5,151 images)
│   ├── Test_IMAGES/{class}/            ← held-out test set (1,407 images)
│   └── Balanced_plus_Augment2/         ← DEPRECATED (data leakage)
├── VIT_New16/                          ← paper best checkpoint + reports
├── VIT_New16_2/                        ← latest training run (OG2, Jul 9 2026)
├── docs/
│   ├── diagrams/                       ← VIT_New16 pipeline PNGs (verified vs script)
│   └── PAPER_TABLES.md / .pdf          ← paper tables (New14–16 + variants)
├── scripts/
│   ├── generate_pipeline_diagrams.py
│   └── generate_paper_tables.py
│   ├── models/best_model.pth
│   ├── plots/
│   └── reports/
├── TEST_RESULTS/                       ← test run outputs (timestamped)
├── docs/                               ← AI memory files (this folder)
├── canvases/
│   ├── routing-comparison.canvas.tsx   ← flat vs hard vs soft routing across 3 checkpoints
│   └── routing-mechanism.canvas.tsx    ← binary margin analysis (why soft routing works)
├── analyze_routing_confidence.py       ← margin/uncertainty analysis script
└── PROJECT_CONTEXT.md                  ← root-level compressed memory
```

## Important Classes / Functions
| Name | File | Purpose |
|------|------|---------|
| `Config` | `train_vit_balanced_partial.py` | All hyperparameters — edit `output_dir` and `unfreeze_from_block` per run |
| `FocalLoss` | `train_vit_balanced_partial.py` | Combined focal + label smoothing loss |
| `soft_hierarchical_predict_normalized` | both scripts | **Primary** inference — normalized soft routing `P(k)=P(group)×P(k\|group)` |
| `hierarchical_predict` | both scripts | Hard gate inference — kept for comparison only |
| `MammogramDataset` | both scripts | Grayscale→RGB replication, ImageNet norm |
| `benign_malignant_confusion_penalty` | `train_vit_balanced_partial.py` | Extra training penalty for benign↔malignant errors |

## Coding Conventions
- **Always ask before editing any `.py` file** — show the exact diff first
- **Never launch training as a background shell** — user runs it in their own terminal (prevents checkpoint file collisions)
- **No Unicode in print/file-write** — Windows cp1252 crashes on `✓ ⚠️ →`. Use `[BEST]`, `[STOP]`, `->` etc.
- **PowerShell** — no `&&`; use `;` or separate commands
- **`weights_only=False`** on every `torch.load` call
