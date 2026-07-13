# ARCHITECTURE.md
_Last updated: 2026-07-09_

## Base Model
- **ViT-Base-Patch16-224** (`google/vit-base-patch16-224`)
- Pretrained: ImageNet-21k → ImageNet-1k
- Input: 224×224×3 (RGB)
- Patch size: 16×16 → 196 patches + 1 CLS token
- Hidden dim: 768 · Attention heads: 12 · Layers: 12 · MLP dim: 3072

## Dual-Head Architecture
```
Input image (grayscale → 3-channel replicated)
    ↓
ViT backbone (12 transformer blocks)
    ↓
CLS token [batch, 768]
    ├── model.classifier:        Dropout(0.45) → Linear(768→4)   [4-class subtype]
    └── model.binary_classifier: Dropout(0.45) → Linear(768→2)   [benign vs malignant]
```

## Hierarchical Inference

### Primary method: `soft_hierarchical_predict_normalized` (adopted Jul 2026)
```
Input: raw 4-class logits, raw binary logits

P_group   = softmax(binary_logits)          # P(benign), P(malignant)
P_4class  = softmax(4class_logits)          # unconditional probs

For benign  group (classes 0,1): P(k|benign)    = P_4class[k] / (P_4class[0]+P_4class[1])
For malignant group (classes 2,3): P(k|mal)     = P_4class[k] / (P_4class[2]+P_4class[3])

Joint: P(k) = P(group_k) × P(k | group_k)
Prediction = argmax(joint)
```
Enforces clinical hierarchy while softly weighting by binary head confidence.
Beats hard routing by +0.43 pp on New16, +1.92 pp on New15, +0.31 pp on New14.

### Legacy: `hierarchical_predict` (hard gate — comparison only)
```
Step 1: binary_head → is_benign (softmax, argmax)   — hard decision
Step 2: if benign   → pick argmax of 4-class[:, 0:2]
        if malignant → pick argmax of 4-class[:, 2:4]
```

> **Note:** Both functions expect **raw logits** as input (not softmax probabilities).
> Passing softmax outputs triggers double-softmax and silently degrades accuracy.

## Two-Phase Training

### Phase 1 — Head Only (50 epochs)
- Freeze: ALL 12 transformer blocks
- Train: `classifier` + `binary_classifier` only
- Trainable params: ~4,600 / 85.8M (0.01%)
- LR: 5e-5, CosineAnnealingLR
- Saves: `best_model.pth` on best weighted val F1

### Phase 2 — Partial Fine-tuning (150 epochs)
- **Reload Phase 1 best checkpoint first** (bug fix — New15+)
- Unfreeze: last N transformer blocks + both heads
- Current (VIT_New16): `unfreeze_from_block=9` → blocks 9,10,11 (3 blocks)
- LR: backbone layers 1e-5, classifier layers 2e-5 (differential)
- CosineAnnealingLR, early stopping patience=100 (intentionally loose — see D8)

### Block Count vs Performance
| Blocks | Config | Val Acc | Gap | Best Epoch |
|--------|--------|---------|-----|------------|
| 4 (8–11) | New14 | 58.1% | 21.4 pp | 134 |
| 2 (10–11) | New15 | ~54.2% | ~10.8 pp | 101 |
| **3 (9–11)** | **New16** | **57.42%** | **15.75 pp** | **127** |
- 4 blocks → later convergence, heavier overfitting
- 2 blocks → early plateau, val drops
- 3 blocks → sweet spot

## Loss Function
```python
loss = 0.60 * FocalLoss(outputs_4class, labels,       # primary
           alpha=1.0, gamma=2.0, weight=class_weights, label_smoothing=0.1)
     + 0.35 * FocalLoss(binary_outputs, binary_labels, # auxiliary
           alpha=1.0, gamma=2.0, label_smoothing=0.05)
     + 0.05 * benign_malignant_confusion_penalty(outputs_4class, labels)

# Validation: loss = 4-class FocalLoss only (no confusion penalty)
```

## Data Pipeline
- **Paper runs (New14–16):** `Dataset/ORIGINAL_IMAGES` — 5,727 images → train 4,581 / val 1,146
- **Current script Config:** `Dataset/OG2` — 5,151 images → train 4,120 / val 1,031 (VIT_New16_2, Jul 2026)
- **Split:** 80% train / 20% val (stratified, random_state=42)
- **Test:** `Dataset/Test_IMAGES` (1,407) — separate folder, never seen during training
- **Normalisation:** ImageNet mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]
- **Class weights:** inverse frequency on train set

### Train Augmentation
```python
RandomAffine(degrees=15, translate=(0.06,0.06), scale=(0.95,1.05))
RandomHorizontalFlip(p=0.5)
ColorJitter(brightness=0.2, contrast=0.2)
GaussianNoise(σ=0.01, p=0.2)
RandomErasing(p=0.1, scale=(0.02,0.06))
```
Val/Test: Resize → ToTensor → Normalize only.

## DataLoader Settings
```python
batch_size=16, num_workers=4, pin_memory=True,
prefetch_factor=2, persistent_workers=True
```
`mkdir` calls must be in `main()` NOT in `Config.__init__` — Windows DataLoader workers
re-import the module and re-run `__init__`, creating duplicate output folders.

## Pipeline Diagrams
Verified against `train_vit_balanced_partial.py` (Jul 2026):
- `docs/diagrams/VIT_New16_Complete_Pipeline.png` — full training flow
- `docs/diagrams/VIT_New16_Phase2_Diagram.png` — Phase 2 forward / loss / validation routing
- Regenerate: `python scripts/generate_pipeline_diagrams.py`
