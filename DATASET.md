# DATASET.md — Dataset Description

*Last updated: 2026-07-09*

## Source

**CBIS-DDSM** (Curated Breast Imaging Subset of DDSM)  
Digital Database for Screening Mammography — curated and standardised subset.  
Images are full-field digital mammograms (FFDM) in grayscale.

---

## Classes (4-class problem)


| Label               | Index | Description                             |
| ------------------- | ----- | --------------------------------------- |
| Benign_calcified    | 0     | Benign lesion, calcification subtype    |
| Benign_mass         | 1     | Benign lesion, mass subtype             |
| Malignant_calcified | 2     | Malignant lesion, calcification subtype |
| Malignant_mass      | 3     | Malignant lesion, mass subtype          |


**Clinical hierarchy:** Classes 0–1 = Benign · Classes 2–3 = Malignant  
Binary label: `(label >= 2).long()` → 0=benign, 1=malignant

---



## Dataset Folder Overview

```
Dataset/
├── ORIGINAL_IMAGES/        ← Paper models New14–16 (5,727 images)
├── OG2/                    ← Current train_vit_balanced_partial.py Config (5,151 images)
├── Test_IMAGES/            ← Held-out test set (never used in training)
├── Balanced/               ← Early balanced dataset (unclear if used)
├── Balanced_plus_Augment/  ← Intermediate augmented version (superseded)
└── Balanced_plus_Augment2/ ← DEPRECATED — caused data leakage (used for New13_2)
```

---



## Dataset Versions



### ORIGINAL_IMAGES (Paper runs — New14–16)

**Role:** Raw, unaugmented CBIS-DDSM images used for all published model comparisons.  
**Path:** `c:\Documents\Research\Cancer2\Dataset\ORIGINAL_IMAGES\{class_name}\`


| Class               | Count     |
| ------------------- | --------- |
| Benign_calcified    | 2,003     |
| Benign_mass         | 1,362     |
| Malignant_calcified | 1,088     |
| Malignant_mass      | 1,274     |
| **Total**           | **5,727** |


Class imbalance: Benign_calcified is ~1.8× larger than Malignant_calcified.  
Handled via inverse-frequency class weights in loss function.

### Balanced (Unknown / Early)




| Class               | Count     |
| ------------------- | --------- |
| Benign_calcified    | 2,003     |
| Benign_mass         | 2,000     |
| Malignant_calcified | 2,000     |
| Malignant_mass      | 2,000     |
| **Total**           | **8,003** |




### Balanced_plus_Augment (Superseded)




| Class               | Count     |
| ------------------- | --------- |
| Benign_calcified    | 2,003     |
| Benign_mass         | 2,000     |
| Malignant_calcified | 2,000     |
| Malignant_mass      | 2,000     |
| **Total**           | **8,003** |


Note: identical counts to `Balanced` — augmentation appears to be replacing images in-place, not adding extra files.

### Balanced_plus_Augment2 (DEPRECATED — do not use)


| Class               | Count     |
| ------------------- | --------- |
| Benign_calcified    | 2,003     |
| Benign_mass         | 2,000     |
| Malignant_calcified | 2,000     |
| Malignant_mass      | 2,000     |
| **Total**           | **8,003** |




### OG2 (Current script default — VIT_New16_2)

**Role:** Subset of original images (fewer Benign_mass and Malignant_mass). Currently set in `Config.data_dir`.  
**Used by:** VIT_New16_2 (Jul 2026).  
**Path:** `c:\Documents\Research\Cancer2\Dataset\OG2\{class_name}\`


| Class               | Count     |
| ------------------- | --------- |
| Benign_calcified    | 2,003     |
| Benign_mass         | 1,081     |
| Malignant_calcified | 1,088     |
| Malignant_mass      | 979       |
| **Total**           | **5,151** |

**80/20 split (seed=42):** train 4,120 · val 1,031

**VIT_New16_2 results (Jul 9, 2026):** val acc 56.06%, val F1 0.5655, best epoch 171.
### Test_IMAGES (Held-out, never used in training)

**Path:** `c:\Documents\Research\Cancer2\Dataset\Test_IMAGES\{class_name}\`


| Class               | Count     |
| ------------------- | --------- |
| Benign_calcified    | 394       |
| Benign_mass         | 462       |
| Malignant_calcified | 257       |
| Malignant_mass      | 294       |
| **Total**           | **1,407** |


---



## Train / Val Split

- **Method:** Stratified random split, `random_state=42`
- **Ratio:** 80% train / 20% val
- **Level:** File-level (not patient-level — see known limitation below)

### ORIGINAL_IMAGES (New14–16)

| Split | Samples |
| ----- | ------- |
| Train | 4,581   |
| Val   | 1,146   |
| Test  | 1,407 (separate folder) |

### OG2 (VIT_New16_2)

| Split | Samples |
| ----- | ------- |
| Train | 4,120   |
| Val   | 1,031   |
| Test  | 1,407 (same held-out folder; not yet evaluated for New16_2) |


### Train Class Distribution


| Class               | Count |
| ------------------- | ----- |
| Benign_calcified    | 1,602 |
| Benign_mass         | 1,090 |
| Malignant_calcified | 870   |
| Malignant_mass      | 1,019 |




### Val Class Distribution


| Class               | Count |
| ------------------- | ----- |
| Benign_calcified    | 401   |
| Benign_mass         | 272   |
| Malignant_calcified | 218   |
| Malignant_mass      | 255   |


---



## Image Preprocessing

All images preprocessed the same way at load time:

```python
image = Image.open(path).convert('L')               # load as grayscale
image = Image.merge('RGB', (image, image, image))   # replicate to 3 channels
# → meets ViT's 3-channel requirement while preserving grayscale nature
```

**Resize:** 224×224 (ViT input requirement)  
**Normalisation:** ImageNet stats  

```python
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

---



## Train Augmentation (applied only to training set)

```python
RandomAffine(degrees=15, translate=(0.06, 0.06), scale=(0.95, 1.05))
RandomHorizontalFlip(p=0.5)
ColorJitter(brightness=0.2, contrast=0.2)
GaussianNoise(mean=0.0, sigma=0.01, p=0.2)   # simulates scanner variability
RandomErasing(p=0.1, scale=(0.02, 0.06))     # forces global context use
```

**Medical justification:**

- Horizontal flip: breast left/right symmetry is valid
- Rotation ≤15°: preserves mass boundaries and calcification details
- No vertical flip: anatomically invalid for mammograms
- No aggressive cropping: calcifications and spiculations must not be lost

Val and Test: Resize → ToTensor → Normalize only (no augmentation).

---



## Class Weights

Computed at runtime from train distribution (inverse frequency):

```python
class_counts  = np.bincount(train_labels)
class_weights = total_samples / (len(class_counts) * class_counts)
```


| Class               | Approx. Weight |
| ------------------- | -------------- |
| Benign_calcified    | 0.715          |
| Benign_mass         | 1.051          |
| Malignant_calcified | 1.316          |
| Malignant_mass      | 1.124          |


Passed to `FocalLoss` as `weight` parameter.

---



## Known Limitations

1. **File-level split (not patient-level):** A single patient may have multiple mammogram images, and those images can appear in both train and val. True patient-level split requires CBIS-DDSM metadata CSV — not yet implemented.
2. **Class imbalance persists:** Benign_calcified (2,003) vs Malignant_calcified (1,088) — 1.84× ratio. Partially corrected by class weights and focal loss.
3. **Grayscale→RGB approximation:** Replicating the grayscale channel 3× satisfies ViT's input shape but loses any potential multi-channel mammographic information. Standard practice for ViT on grayscale medical images.

