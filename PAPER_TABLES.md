# ViT Dual-Head Mammography — Paper Tables
_Generated: 2026-07-09. Source: train/val JSON reports + `batch_test_summary_20260709_004427.json`._

Backbone: ViT-Base-Patch16-224 on CBIS-DDSM (4 classes). Test set N=1,407.
Test inference: normalized soft hierarchical routing unless noted.

---

## Table 1 — Architectural Progression

_Evolution of design choices. Not a controlled single-variable ablation._

| Model | Dual-Head | Focal | Confusion Pen. | Hierarchical | P2 Blocks | Dropout | Original Data | P1 Ep | P2 Ep |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| VIT_New | No | No | No | No | 4 | default | Yes | 30 | 20 |
| VIT_New2 | No | No | No | No | 4 | default | Yes | 30 | 20 |
| VIT_New3 | No | No | No | No | 4 | default | Yes | 30 | 20 |
| VIT_New4 | No | No | No | No | 4 | 0.5 | No | 30 | 20 |
| VIT_New5 | No | No | No | No | 4 | - | No | 30 | 20 |
| VIT_New6 | Yes | No | No | No | 4 | 0.5 | No | 30 | 50 |
| VIT_New7 | Yes | No | No | No | 4 | ~0.5 | No | 30 | 50 |
| VIT_New8 | Yes | Yes | Yes | No | 4 | 0.6 | No | 30 | 50 |
| VIT_New8_2 | Yes | Yes | Yes | No | 4 | 0.6 | No | 30 | 100 |
| VIT_New9 | Yes | Yes | Yes | No | 4 | 0.6 | No | 30 | 100 |
| VIT_New9_4blocks | Yes | Yes | Yes | No | 4 | 0.6 | No | 30 | 100 |
| VIT_New9_8blocks | Yes | Yes | Yes | No | 8 | 0.6 | No | 30 | 100 |
| VIT_New10 | Yes | Yes | Yes | No | 4 | - | No | - | - |
| VIT_New11 | Yes | Yes | Yes | Yes | 4 | 0.6 | No | 30 | 150 |
| VIT_New12 | Yes | Yes | Yes | Yes | 4 | 0.3 | No | 50 | 150 |
| VIT_New13 | Yes | Yes | Yes | Yes | 2 | 0.45 | No | 50 | 150 |
| VIT_New13_2 | Yes | Yes | Yes | Yes | 4 | 0.45 | No | 50 | 150 |
| VIT_New14 | Yes | Yes | Yes | Yes | 4 | 0.45 | Yes | 50 | 150 |
| VIT_New15 | Yes | Yes | Yes | Yes | 2 | 0.45 | Yes | 50 | 81 |
| VIT_New16 | Yes | Yes | Yes | Yes | 3 | 0.45 | Yes | 50 | 150 |

---

## Table 2 — Performance (Train / Val / Test)

_Macro-averaged Acc, F1, AUC. New1-5: no test (no binary head). New15: corrupted train/val checkpoint._

| Model | Tr Acc | Tr F1 | Tr AUC | Val Acc | Val F1 | Val AUC | Te Acc | Te F1 | Te AUC |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| VIT_New | 63.00 | 62.27 | - | 57.14 | 55.66 | - | - | - | - |
| VIT_New2 | 60.38 | 59.68 | - | 54.28 | 53.26 | - | - | - | - |
| VIT_New3 | 63.96 | 63.84 | 0.8861 | 56.81 | 56.66 | 0.8292 | - | - | - |
| VIT_New4 | 63.96 | 63.84 | 0.8861 | 56.81 | 56.66 | 0.8292 | - | - | - |
| VIT_New5 | 68.63 | 68.62 | 0.9015 | 59.34 | 59.07 | 0.8448 | - | - | - |
| VIT_New6 | 82.61 | 82.60 | 0.9657 | 67.52 | 67.41 | 0.8806 | 40.51 | 39.47 | 0.7045 |
| VIT_New7 | 81.99 | 81.98 | 0.9639 | 66.52 | 66.45 | 0.8798 | 40.94 | 39.88 | 0.7076 |
| VIT_New8 | 66.14 | 66.12 | 0.8920 | 59.65 | 59.52 | 0.8430 | 40.01 | 38.63 | 0.7142 |
| VIT_New8_2 | 87.10 | 87.10 | 0.9806 | 66.83 | 66.83 | 0.8832 | 48.47 | 47.65 | 0.7426 |
| VIT_New9 | 87.11 | 87.11 | 0.9806 | 66.90 | 66.89 | 0.8832 | 48.47 | 47.65 | 0.7426 |
| VIT_New9_4blocks | 99.28 | 99.28 | 0.9999 | 75.58 | 75.58 | 0.9197 | 49.89 | 48.54 | 0.7439 |
| VIT_New9_8blocks | 93.24 | 93.24 | 0.9938 | 70.21 | 70.20 | 0.8934 | 48.33 | 47.43 | 0.7422 |
| VIT_New10 | 92.86 | 92.86 | 0.9938 | 69.39 | 69.40 | 0.8931 | 48.76 | 47.81 | 0.7426 |
| VIT_New11 | 95.35 | 95.34 | 0.9970 | 70.96 | 70.96 | 0.8970 | 48.76 | 47.99 | 0.7381 |
| VIT_New12 | 96.94 | 96.94 | 0.9991 | 71.02 | 71.07 | 0.8969 | 47.26 | 46.49 | 0.7272 |
| VIT_New13 | 76.46 | 76.47 | 0.9461 | 64.08 | 64.02 | 0.8817 | 49.54 | 48.47 | 0.7555 |
| VIT_New13_2 | 89.64 | 89.65 | 0.9880 | 69.58 | 69.63 | 0.9013 | 48.76 | 47.74 | 0.7429 |
| VIT_New14 | 79.46 | 78.83 | 0.9603 | 58.12 | 57.11 | 0.8297 | 46.98 | 46.59 | 0.7428 |
| VIT_New15 | 47.22 | 45.47 | 0.7664 | 46.07 | 43.68 | 0.7368 | 43.57 | 41.59 | 0.6855 |
| VIT_New16 | 73.17 | 72.46 | 0.9340 | 57.42 | 55.79 | 0.8249 | 47.48 | 46.60 | 0.7497 |

---

## Table 3 — Inference Routing Ablation

_Same checkpoint weights, N=1,407. AUC identical across methods per model._

### Panel A — All dual-head models

| Model | Flat Acc/F1 | Hard Acc/F1 | Soft-Unnorm Acc/F1 | Soft-Norm Acc/F1 | Best |
|---|:---:|:---:|:---:|:---:|:---:|
| VIT_New6 | 40.58/39.43 | 40.87/39.86 | 40.65/39.50 | 40.51/39.47 | Hard |
| VIT_New7 | 41.15/39.97 | 41.22/40.20 | 41.08/39.87 | 40.94/39.88 | Hard |
| VIT_New8 | 39.52/38.14 | 40.58/39.35 | 39.87/38.67 | 40.01/38.63 | Hard |
| VIT_New8_2 | 48.47/47.59 | 48.47/47.61 | 48.97/48.07 | 48.47/47.65 | Soft-Unnorm |
| VIT_New9 | 48.47/47.59 | 48.40/47.54 | 48.97/48.07 | 48.47/47.65 | Soft-Unnorm |
| VIT_New9_4blocks | 50.25/49.09 | 49.82/48.44 | 49.89/48.61 | 49.89/48.54 | Flat |
| VIT_New9_8blocks | 48.47/47.62 | 48.76/47.76 | 48.26/47.44 | 48.33/47.43 | Hard |
| VIT_New10 | 48.76/47.84 | 49.32/48.36 | 48.83/47.96 | 48.76/47.81 | Hard |
| VIT_New11 | 48.90/48.04 | 48.69/47.87 | 48.47/47.64 | 48.76/47.99 | Flat |
| VIT_New12 | 47.05/46.24 | 47.05/46.33 | 46.98/46.14 | 47.26/46.49 | Soft-Norm |
| VIT_New13 | 49.75/48.65 | 49.61/48.51 | 49.89/48.79 | 49.54/48.47 | Soft-Unnorm |
| VIT_New13_2 | 49.18/48.16 | 48.61/47.64 | 48.83/47.81 | 48.76/47.74 | Flat |
| VIT_New14 | 45.77/45.55 | 46.62/46.10 | 46.55/46.26 | 46.98/46.59 | Soft-Norm |
| VIT_New15 | 38.17/37.61 | 41.65/38.96 | 40.30/39.46 | 43.57/41.59 | Soft-Norm |
| VIT_New16 | 46.20/45.65 | 47.05/46.00 | 46.48/45.80 | 47.48/46.60 | Soft-Norm |

### Panel B — Original-image models (New14, New15, New16)

| Method | New14 Acc | New14 F1 | New15 Acc | New15 F1 | New16 Acc | New16 F1 | Mean Acc |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Flat argmax | 45.77 | 45.55 | 38.17 | 37.61 | 46.20 | 45.65 | 43.38 |
| Hard hierarchical | 46.62 | 46.10 | 41.65 | 38.96 | 47.05 | 46.00 | 45.11 |
| Soft unnormalized | 46.55 | 46.26 | 40.30 | 39.46 | 46.48 | 45.80 | 44.44 |
| Soft normalized | 46.98 | 46.59 | 43.57 | 41.59 | 47.48 | 46.60 | 46.01 |

**Soft-norm vs hard mean gain: +0.90 pp Acc**

---

## Table 4 — Generalization Gaps

_Gaps in percentage points (pp). AUC gaps x100 (0.01 AUC = 1.0 pp)._

### Accuracy (%)

| Model | Train | Val | Test | Train-Val | Val-Test |
|---|:---:|:---:|:---:|:---:|:---:|
| VIT_New | 63.00 | 57.14 | - | +5.9 | - |
| VIT_New2 | 60.38 | 54.28 | - | +6.1 | - |
| VIT_New3 | 63.96 | 56.81 | - | +7.1 | - |
| VIT_New4 | 63.96 | 56.81 | - | +7.1 | - |
| VIT_New5 | 68.63 | 59.34 | - | +9.3 | - |
| VIT_New6 | 82.61 | 67.52 | 40.51 | +15.1 | +27.0 |
| VIT_New7 | 81.99 | 66.52 | 40.94 | +15.5 | +25.6 |
| VIT_New8 | 66.14 | 59.65 | 40.01 | +6.5 | +19.6 |
| VIT_New8_2 | 87.10 | 66.83 | 48.47 | +20.3 | +18.4 |
| VIT_New9 | 87.11 | 66.90 | 48.47 | +20.2 | +18.4 |
| VIT_New9_4blocks | 99.28 | 75.58 | 49.89 | +23.7 | +25.7 |
| VIT_New9_8blocks | 93.24 | 70.21 | 48.33 | +23.0 | +21.9 |
| VIT_New10 | 92.86 | 69.39 | 48.76 | +23.5 | +20.6 |
| VIT_New11 | 95.35 | 70.96 | 48.76 | +24.4 | +22.2 |
| VIT_New12 | 96.94 | 71.02 | 47.26 | +25.9 | +23.8 |
| VIT_New13 | 76.46 | 64.08 | 49.54 | +12.4 | +14.5 |
| VIT_New13_2 | 89.64 | 69.58 | 48.76 | +20.1 | +20.8 |
| VIT_New14 | 79.46 | 58.12 | 46.98 | +21.3 | +11.1 |
| VIT_New15 | 47.22 | 46.07 | 43.57 | +1.1 | +2.5 |
| VIT_New16 | 73.17 | 57.42 | 47.48 | +15.8 | +9.9 |

### F1 macro (%)

| Model | Train | Val | Test | Train-Val | Val-Test |
|---|:---:|:---:|:---:|:---:|:---:|
| VIT_New | 62.27 | 55.66 | - | +6.6 | - |
| VIT_New2 | 59.68 | 53.26 | - | +6.4 | - |
| VIT_New3 | 63.84 | 56.66 | - | +7.2 | - |
| VIT_New4 | 63.84 | 56.66 | - | +7.2 | - |
| VIT_New5 | 68.62 | 59.07 | - | +9.5 | - |
| VIT_New6 | 82.60 | 67.41 | 39.47 | +15.2 | +27.9 |
| VIT_New7 | 81.98 | 66.45 | 39.88 | +15.5 | +26.6 |
| VIT_New8 | 66.12 | 59.52 | 38.63 | +6.6 | +20.9 |
| VIT_New8_2 | 87.10 | 66.83 | 47.65 | +20.3 | +19.2 |
| VIT_New9 | 87.11 | 66.89 | 47.65 | +20.2 | +19.2 |
| VIT_New9_4blocks | 99.28 | 75.58 | 48.54 | +23.7 | +27.0 |
| VIT_New9_8blocks | 93.24 | 70.20 | 47.43 | +23.0 | +22.8 |
| VIT_New10 | 92.86 | 69.40 | 47.81 | +23.5 | +21.6 |
| VIT_New11 | 95.34 | 70.96 | 47.99 | +24.4 | +23.0 |
| VIT_New12 | 96.94 | 71.07 | 46.49 | +25.9 | +24.6 |
| VIT_New13 | 76.47 | 64.02 | 48.47 | +12.5 | +15.6 |
| VIT_New13_2 | 89.65 | 69.63 | 47.74 | +20.0 | +21.9 |
| VIT_New14 | 78.83 | 57.11 | 46.59 | +21.7 | +10.5 |
| VIT_New15 | 45.47 | 43.68 | 41.59 | +1.8 | +2.1 |
| VIT_New16 | 72.46 | 55.79 | 46.60 | +16.7 | +9.2 |

### AUC macro

| Model | Train | Val | Test | Train-Val | Val-Test |
|---|:---:|:---:|:---:|:---:|:---:|
| VIT_New | - | - | - | - | - |
| VIT_New2 | - | - | - | - | - |
| VIT_New3 | 0.8861 | 0.8292 | - | +5.7 | - |
| VIT_New4 | 0.8861 | 0.8292 | - | +5.7 | - |
| VIT_New5 | 0.9015 | 0.8448 | - | +5.7 | - |
| VIT_New6 | 0.9657 | 0.8806 | 0.7045 | +8.5 | +17.6 |
| VIT_New7 | 0.9639 | 0.8798 | 0.7076 | +8.4 | +17.2 |
| VIT_New8 | 0.8920 | 0.8430 | 0.7142 | +4.9 | +12.9 |
| VIT_New8_2 | 0.9806 | 0.8832 | 0.7426 | +9.7 | +14.1 |
| VIT_New9 | 0.9806 | 0.8832 | 0.7426 | +9.7 | +14.1 |
| VIT_New9_4blocks | 0.9999 | 0.9197 | 0.7439 | +8.0 | +17.6 |
| VIT_New9_8blocks | 0.9938 | 0.8934 | 0.7422 | +10.0 | +15.1 |
| VIT_New10 | 0.9938 | 0.8931 | 0.7426 | +10.1 | +15.0 |
| VIT_New11 | 0.9970 | 0.8970 | 0.7381 | +10.0 | +15.9 |
| VIT_New12 | 0.9991 | 0.8969 | 0.7272 | +10.2 | +17.0 |
| VIT_New13 | 0.9461 | 0.8817 | 0.7555 | +6.4 | +12.6 |
| VIT_New13_2 | 0.9880 | 0.9013 | 0.7429 | +8.7 | +15.8 |
| VIT_New14 | 0.9603 | 0.8297 | 0.7428 | +13.1 | +8.7 |
| VIT_New15 | 0.7664 | 0.7368 | 0.6855 | +3.0 | +5.1 |
| VIT_New16 | 0.9340 | 0.8249 | 0.7497 | +10.9 | +7.5 |

---

## Notes

- **Table 1** documents cumulative architecture changes across iterations.
- **Table 2** test column uses soft-normalized routing on held-out test set.
- **Table 3** is a true ablation (inference only, same weights).
- **Table 4** Train-Val = overfitting; Val-Test = generalization to test.
- New15 train/val metrics reflect corrupted checkpoint (B7 in BUGS.md).
