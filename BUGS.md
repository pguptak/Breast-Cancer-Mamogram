# BUGS.md — Bugs Found and Fixed
_Last updated: 2026-07-08_

## B1: `use_csv` AttributeError on Test Script Startup [FIXED]
**File:** `test_vit_dual_head.py`  
**Symptom:** `AttributeError: 'Config' object has no attribute 'use_csv'` immediately on launch.  
**Cause:** `use_csv` was referenced but never defined in `Config`.  
**Fix:** Added `use_csv = False` to `Config` class.

## B2: Windows cp1252 Unicode Crash [FIXED]
**Files:** Both scripts  
**Symptom:** `UnicodeEncodeError: 'charmap' codec can't encode character '\u2713'` (or `⚠️`, `→`) when printing or writing `.txt` reports.  
**Cause:** Windows default encoding is cp1252; these characters are not in that codepage.  
**Fix:**
- Replaced `✓` with `[BEST]`, `⚠️` with `[STOP]` in all `print()` calls
- Added `encoding='utf-8'` to all `open()` calls for file writing
- Replaced `→` with `->` in written strings

## B3: Duplicate Test Output Folders [FIXED]
**File:** `test_vit_dual_head.py`  
**Symptom:** 5 timestamped result folders created per single test run.  
**Cause:** `Config.__init__` called `mkdir`. Windows DataLoader with `num_workers=4` re-imports the module in each worker subprocess, running `__init__` 4 extra times at slightly different timestamps.  
**Fix:** Moved all `mkdir` calls from `Config.__init__` to `main()` only.

## B4: `torch.load` FutureWarning [FIXED]
**Files:** Both scripts  
**Symptom:** `FutureWarning: You are using torch.load with weights_only=False (the current default)...`  
**Fix:** Added `weights_only=False` explicitly to every `torch.load(...)` call.

## B5: Phase 2 Started from Phase 1 Last Epoch, Not Best [FIXED]
**File:** `train_vit_balanced_partial.py`  
**Symptom:** Phase 2 fine-tuning started from a potentially worse state than Phase 1's peak.  
**Cause:** After Phase 1 loop ended, the model state was whatever the last epoch produced, not the best checkpoint.  
**Fix (New15+):** Added before Phase 2 loop:
```python
p1_checkpoint = torch.load(config.output_dir / "models" / "best_model.pth", weights_only=False)
model.load_state_dict(p1_checkpoint['model_state_dict'])
```

## B6: `unfreeze_from_block=8` Comment/Code Mismatch [FIXED]
**File:** `train_vit_balanced_partial.py`  
**Symptom:** Comment said "unfreeze last 2 blocks (10-11)" but `unfreeze_from_block=8` actually unfroze 4 blocks (8–11).  
**Cause:** Comment from original design intent was never updated to match the code.  
**Fix:** Changed to `unfreeze_from_block=10` (New15, 2 blocks) then `9` (New16, 3 blocks) to match intent.

## B7: VIT_New15 Final Evaluation on Wrong Checkpoint [KNOWN — NOT RE-RUN]
**File:** `train_vit_balanced_partial.py` (runtime issue)  
**Symptom:** Final evaluation report shows epoch 31, F1=0.4584 instead of best epoch 101, F1=0.5423.  
**Cause:** A background training shell (accidentally launched alongside user's terminal run) was running Phase 1 in parallel. It saved its Phase 1 best (epoch 31) to the same `VIT_New15/models/best_model.pth` path, overwriting the Phase 2 best that the main run had saved. Final eval then loaded the overwritten file.  
**Mitigation:** Background shell killed. Training peak F1=0.5423 from training log is reliable. Full re-run not done.  
**Prevention:** Never launch training as a background agent shell. Always have user run it in their own terminal.

## B8: Final Eval `torch.load` Missing `weights_only=False` [FIXED]
**File:** `train_vit_balanced_partial.py` line ~1106  
**Symptom:** FutureWarning on the final evaluation checkpoint load (Phase 1 reload had it, final eval didn't).  
**Fix:** Added `weights_only=False` to the final eval `torch.load` call.

## B9: Hardcoded "Last 4 blocks" in Completion Print [FIXED]
**File:** `train_vit_balanced_partial.py`  
**Symptom:** `print(f"Phase 2: Last 4 blocks + head (...)")` — always printed "4" regardless of actual `num_unfrozen_blocks`.  
**Fix:** Changed to `print(f"Phase 2: Last {num_unfrozen_blocks} blocks + head (...)")`.

## B11: Double Softmax in `run_inference` [FIXED]
**File:** `test_vit_dual_head.py`  
**Symptom:** Soft routing methods appeared weaker than hard routing — soft-unnorm actually **lost** 0.6 pp vs hard on New16 before the fix.  
**Cause:** `run_inference` accumulated `softmax(logits)` probabilities, then prediction functions (`hierarchical_predict`, `soft_hierarchical_predict`) applied `softmax` a second time internally. Double softmax artificially compresses confidence (high-prob classes become less dominant), which specifically hurts methods that multiply probabilities.  
**Fix:** `run_inference` now accumulates and returns raw **logits** (`sum_logits_4`, `sum_logits_b`). Prediction functions receive logits and apply softmax once.  
**Impact:** After fix, soft-normalized routing gained +0.43 pp on New16, +1.92 pp on New15 vs hard.

## B12: Unnormalized Soft Routing Formula [FIXED]
**File:** `test_vit_dual_head.py` (original `soft_hierarchical_predict`)  
**Symptom:** Soft routing occasionally predicted a class from the wrong group (e.g. benign sub-type despite malignant binary prediction).  
**Cause:** Formula `P(class_k) = P(group) × P_4class[k]` is unconditional — the 4-class probability is not renormalized within its group. A very high raw 4-class prob for class 0 (Benign_calc) can override a strong malignant binary signal.  
**Fix:** Added `soft_hierarchical_predict_normalized` using `P(class_k) = P(group) × P(class_k | group)` where `P(class_k | group) = P_4class[k] / Σ_{j in group} P_4class[j]`. This guarantees predictions are always from the binary-head-chosen group when the signal is strong.  
**Impact:** Normalized formula is now the primary inference method in both scripts.

## B13: Stale Loss-Weight Comment [FIXED]
**File:** `train_vit_balanced_partial.py`  
**Symptom:** Comment read `0.6 * primary + 0.25 * auxiliary + 0.15 * confusion_penalty` but actual code weights were `0.35 / 0.05`.  
**Fix:** Updated comment to match code: `0.6 * primary + 0.35 * auxiliary + 0.05 * confusion_penalty`.

## B10: PowerShell `&&` Syntax Error [KNOWN]
**Context:** Agent shell commands  
**Symptom:** `The token '&&' is not a valid statement separator in this version.`  
**Cause:** PowerShell does not support `&&` (bash syntax). Must use `;` or separate commands.  
**Status:** Known — apply `;` in all multi-command shell calls.
