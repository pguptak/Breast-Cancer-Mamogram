# API.md — File Paths, Scripts, and Key APIs
_Last updated: 2026-07-09_

## Key Scripts

### Training
```
c:\Documents\Research\Cancer2\training py\train_vit_balanced_partial.py
```
**Run from:** `c:\Documents\Research\Cancer2\training py\`
```powershell
python train_vit_balanced_partial.py
```
**Current `Config` defaults (check before each run):**
```python
data_dir   = Path(r"c:\Documents\Research\Cancer2\Dataset\OG2")
output_dir = Path(r"c:\Documents\Research\Cancer2\VIT_New16_2")
unfreeze_from_block = 9
```

### Testing
```
c:\Documents\Research\Cancer2\test_vit_dual_head.py
```
**Run from:** `c:\Documents\Research\Cancer2\`
```powershell
python test_vit_dual_head.py
```
**Per-run change needed in `TestConfig`:**
```python
model_path = Path(r"c:\Documents\Research\Cancer2\VIT_New{N}\models\best_model.pth")
```
Output goes to: `TEST_RESULTS\TEST_VIT_New{N}_{timestamp}\`

---

## Data Paths

| Purpose | Path |
|---------|------|
| Train/Val (paper models New14–16) | `c:\Documents\Research\Cancer2\Dataset\ORIGINAL_IMAGES\{class_name}\` |
| Train/Val (current script default) | `c:\Documents\Research\Cancer2\Dataset\OG2\{class_name}\` |
| Test images | `c:\Documents\Research\Cancer2\Dataset\Test_IMAGES\{class_name}\` |
| Augmented (DO NOT USE) | `c:\Documents\Research\Cancer2\Dataset\Balanced_plus_Augment2\` |

**Class names (exact, case-sensitive):**
```python
["Benign_calcified", "Benign_mass", "Malignant_calcified", "Malignant_mass"]
```

---

## Model Output Structure
```
VIT_New{N}/
├── models/
│   └── best_model.pth          ← checkpoint: epoch, model_state_dict, optimizer_state_dict, val_f1
├── plots/
│   ├── training_history.png
│   ├── confusion_matrix_train.png
│   ├── confusion_matrix_validation.png
│   ├── roc_curves_train.png
│   └── roc_curves_validation.png
└── reports/
    ├── summary_report.txt
    ├── training_history.json
    ├── train_report_{timestamp}.json / .txt / .csv
    └── validation_report_{timestamp}.json / .txt / .csv
```

**Checkpoint format:**
```python
torch.save({
    'epoch': int,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'val_f1': float,
}, path)

checkpoint = torch.load(path, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])
```

---

## Model Architecture API

### Loading the Model
```python
from transformers import ViTForImageClassification
import torch.nn as nn

model = ViTForImageClassification.from_pretrained(
    'google/vit-base-patch16-224',
    num_labels=4,
    ignore_mismatched_sizes=True
)
model.classifier = nn.Sequential(
    nn.Dropout(0.45),
    nn.Linear(model.config.hidden_size, 4)   # 768 → 4
)
model.binary_classifier = nn.Sequential(
    nn.Dropout(0.45),
    nn.Linear(model.config.hidden_size, 2)   # 768 → 2
)
```

### Forward Pass
```python
vit_outputs  = model.vit(images)
hidden_states = vit_outputs.last_hidden_state[:, 0]  # CLS token [B, 768]
outputs_4cls  = model.classifier(hidden_states)       # [B, 4]
binary_out    = model.binary_classifier(hidden_states) # [B, 2]
```

### Hierarchical Inference
```python
from train_vit_balanced_partial import soft_hierarchical_predict_normalized, hierarchical_predict

# Primary (validation, checkpointing, test)
preds = soft_hierarchical_predict_normalized(outputs_4cls, binary_out)  # raw logits in

# Legacy comparison only
preds_hard = hierarchical_predict(outputs_4cls, binary_out)
```

### Documentation / Figures
```
c:\Documents\Research\Cancer2\scripts\generate_pipeline_diagrams.py   → docs/diagrams/*.png
c:\Documents\Research\Cancer2\scripts\generate_paper_tables.py        → docs/PAPER_TABLES.md + .pdf
```

---

## Freezing / Unfreezing Blocks

```python
unfreeze_from_block = 9  # unfreeze blocks 9, 10, 11

for name, param in model.named_parameters():
    if 'classifier' in name:
        param.requires_grad = True
    elif 'encoder.layer' in name:
        layer_num = int(name.split('encoder.layer.')[1].split('.')[0])
        param.requires_grad = (layer_num >= unfreeze_from_block)
    else:
        param.requires_grad = False
```

---

## Canvas Files
```
C:\Users\devansh\.cursor\projects\c-Documents-Research-Cancer2\canvases\vit-progression.canvas.tsx
```
Model comparison dashboard — open beside chat in Cursor.

---

## GitHub
```bash
git remote: https://github.com/pguptak/Breast-Cancer-Mamogram
git branch: main_2
```
Push command (PowerShell):
```powershell
git add .
git commit -m "message"
git push origin main_2
```
Large files excluded: `*.pth`, `Dataset/`, `VIT_New*/`, `TEST_RESULTS/`

---

## Environment
| Item | Value |
|------|-------|
| OS | Windows 10 |
| Shell | PowerShell (use `;` not `&&`) |
| Python env | `(test)` conda environment |
| HuggingFace cache | Local — ViT loads offline |
| CUDA | RTX-class GPU (available during normal sessions) |
