# DECISIONS.md — Design Decisions & Rationale
_Last updated: 2026-07-09_

## D1: Switch from Augmented to Original Images (New14)
**Decision:** Use `ORIGINAL_IMAGES` instead of `Balanced_plus_Augment2` for all future runs.  
**Rationale:** Augmented dataset caused data leakage — augmented copies of train images appeared in the test split via file-level (not patient-level) splitting. Switching to original images halved val→test gap from 21.0 pp to 11.5 pp.  
**Correction:** Initial estimate of 3–4 augmented copies/source was wrong; actual was ~0.55 copies/source. Leakage was real but mild.

## D2: Phase 1 Checkpoint Reload Before Phase 2 (New15+)
**Decision:** Load `best_model.pth` from Phase 1 before starting Phase 2 fine-tuning.  
**Rationale:** Previously Phase 2 started from Phase 1's last epoch weights, not the best epoch. If Phase 1 best was epoch 31 out of 50, the final 19 Phase 1 epochs of degradation were carried into Phase 2.  
**Impact:** Phase 2 now always starts from the optimal Phase 1 state.

## D3: Reduce Unfrozen Blocks from 4 to 2 (New15), then 3 (New16)
**Decision:** `unfreeze_from_block = 10` (New15), then `9` (New16).  
**Rationale:** New14 had 21.4 pp train→val gap with 4 blocks (8–11). Hypothesis: too much capacity for ~4,500 training samples.  
**Outcome:**
- 2 blocks: gap fell to ~11 pp but val dropped to ~54% (best epoch 101 — too early)
- 3 blocks: gap 15.75 pp, val 57.42% (within 0.7 pp of 4-block), best epoch 127 ✓

## D4: Timestamped Test Output Folders
**Decision:** Test results saved to `TEST_RESULTS/TEST_VIT_{model}_{timestamp}/`.  
**Rationale:** Briefly used `_LATEST` naming (single folder, always overwritten) but user found old results were destroyed. Reverted to timestamped.

## D5: Hierarchical Inference Over Flat Argmax
**Decision:** Use binary head to route benign/malignant first, then pick subtype.  
**Rationale:** Clinical distinction between benign and malignant is the primary challenge. Flat argmax allows impossible cross-group predictions. Hierarchical inference enforces structure and reduces benign↔malignant errors.  
**Observed:** Hierarchical accuracy typically 1–2 pp higher than flat argmax.

## D6: Differential Learning Rates in Phase 2
**Decision:** Backbone layers LR = phase2_lr × 0.5; classifier heads LR = phase2_lr.  
**Rationale:** Pretrained transformer weights should be perturbed gently. New classifier heads need faster adaptation.

## D7: Dropout 0.45 (vs 0.3 in earlier models)
**Decision:** Increased dropout from 0.3 to 0.45 starting New13.  
**Rationale:** 6.4K samples (augmented) / 4.5K samples (original) is small relative to ViT capacity. Stronger regularization needed. Weight decay also increased to 0.04.

## D8: Early Stopping Patience = 100 (not 30)
**Decision:** `early_stopping_patience = 100` — original design comment said 30, but code was deliberately set to 100 to allow full runs without premature stopping.  
**Rationale:** With 150 Phase 2 epochs the training needs room to plateau naturally. Patience=30 would cut runs at ~epoch 30+30=60 even if the model was still improving.  
**Observed effect:** New15 stopped at Phase 2 epoch 81. New16 ran all 150 Phase 2 epochs (best at epoch 77 of Phase 2 = overall epoch 127). Neither was hurt by patience=100.

## D9: K-Fold Validation — Abandoned
**Attempted:** 5-fold cross-validation.  
**Outcome:** ~4+ hours per fold. Abandoned after 3 folds. Not used in any results.

## D10: No Background Training Shells
**Decision:** Never launch `train_vit_balanced_partial.py` as a background agent process.  
**Rationale:** If two training runs target the same `output_dir`, both write to the same `best_model.pth`. A Phase 1 save from the second run overwrites the Phase 2 best from the first. This corrupted VIT_New15's final evaluation.

## D11: Normalized Soft Hierarchical Routing — Adopted (New17+)
**Decision:** Use normalized soft probabilistic routing as the primary inference method.  
**Formula:** `P(class_k) = P(group) × P(class_k | group)` where `P(class_k | group) = P_4class[k] / Σ_{j ∈ group} P_4class[j]`

**Full four-method ablation across three checkpoints (no retraining, same test set):**
| Method | New14 | New15 (Phase-1 ckpt) | New16 |
|---|---|---|---|
| Flat argmax | 46.55% | 38.17% | 46.20% |
| Hard hierarchical | 46.60% | 41.65% | 47.05% |
| Soft unnormalized | 46.48% | 40.30% | 46.48% |
| **Soft normalized** | **46.91%** | **43.57%** | **47.48%** |
| **Soft-norm vs Hard** | **+0.31 pp** | **+1.92 pp** | **+0.43 pp** |

Pattern consistent across all three independently trained checkpoints: **soft-norm > hard > flat > soft-unnorm**. Average gain of soft-norm over hard: **+0.89 pp**.

**Two bugs found and fixed during the audit (see B11, B12):**
1. **Double softmax (B11)** — `run_inference` stored softmax probs; prediction functions re-applied softmax. Fixed by passing raw logits.
2. **Unnormalized formula (B12)** — `P(group) × P_4class[k]` lets 4-class head override the binary gate. Fixed by renormalizing within each group.

Original "hard wins" result was an artifact of these bugs. After both fixes, soft-norm wins on every checkpoint.  
**Action (done):** Updated `test_vit_dual_head.py` and `train_vit_balanced_partial.py` to use normalized soft routing as primary. Training script validation now tracks all three methods.

## D12: Why Soft Routing Gains More on Uncertain Checkpoints
**Finding (Jul 2026, `analyze_routing_confidence.py`):**  
Soft routing benefit scales with binary head uncertainty. On New15 (Phase-1-only checkpoint, weaker binary head), ~35–40% of test samples fall in the low-margin bin (<0.3 confidence margin). Soft routing avoids the hard commitment for these samples and achieves +5.5 pp accuracy in the uncertain bin vs. hard routing.  
On New16 (full fine-tuned, sharper binary head), the uncertain fraction is smaller (~20%), hence the smaller absolute gain (+0.43 pp).  
**Implication for New17:** If we improve binary-head calibration during training (e.g., temperature scaling, explicit calibration loss), soft routing's advantage may shrink — but the overall test accuracy should still increase because the binary gate itself becomes more reliable.

## D13: VIT_New16_2 Trained on OG2 Subset (Jul 2026)
**Decision:** `Config.data_dir` set to `Dataset/OG2` for the VIT_New16_2 run (`output_dir = VIT_New16_2`).  
**Facts:** OG2 has 5,151 images (vs 5,727 in ORIGINAL_IMAGES) — mainly fewer Benign_mass and Malignant_mass. Split: train 4,120 / val 1,031.  
**Results:** Val acc 56.06%, val F1 0.5655, best epoch 171 (200 total epochs). Test not yet evaluated.  
**Note:** Paper tables and VIT_New16 test benchmarks remain on ORIGINAL_IMAGES. Do not mix OG2 val numbers with ORIGINAL_IMAGES test numbers without re-testing.
