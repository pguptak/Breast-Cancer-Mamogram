"""
test_vit_dual_head.py
=====================
Test-set evaluation script for the ViT dual-head hierarchical model trained by
train_vit_balanced_partial.py (VIT_New10 – New13_2).

Exactly mirrors the training architecture:
  - ViT-Base-Patch16-224 backbone (google/vit-base-patch16-224)
  - Main 4-class head:   Dropout(0.45) → Linear(768, 4)
  - Binary benign/malignant head: Dropout(0.45) → Linear(768, 2)
  - Grayscale → replicated-RGB image loading (same as training)
  - ImageNet normalisation ([0.485, 0.456, 0.406] / [0.229, 0.224, 0.225])
  - Hierarchical inference: binary gate → subtype prediction

Usage:
  python test_vit_dual_head.py
  (edit the Config paths at the top before running)

Optional TTA:  set Config.tta_passes > 1 to average probabilities over multiple
               augmented crops (same augmentation pipeline as training).
"""

import warnings
warnings.filterwarnings('ignore', message='h5py is running against HDF5')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.v2 as T
from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve,
)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime
from transformers import ViTForImageClassification

torch.manual_seed(42)
np.random.seed(42)


# ============================================================
# CONFIGURATION  ← edit these before running
# ============================================================
class Config:
    # ---- Checkpoint to evaluate ----
    model_path = Path(r"c:\Documents\Research\Cancer2\VIT_New13_2\models\best_model.pth")

    # ---- Test data source ----
    # use_csv = True  → build test set from CBIS-DDSM CSVs + archive(1)/jpeg (600 images)
    # use_csv = False → load from test_data_dir folder (228 images in Test_IMAGES)
    # use_csv = False

    # CSV paths (FULL mass + FULL calc test CSVs)
   # csv_mass_test = Path(r"c:\Documents\Research\Cancer2\FILES8\1.FULL-mass_test_with_images.csv")
   # csv_calc_test = Path(r"c:\Documents\Research\Cancer2\FILES8\4.4FULL-calc_test_with_images.csv")
   # jpeg_base     = Path(r"c:\Documents\Research\Cancer2\archive (1)\jpeg")

    # Fallback folder (used when use_csv = False)
    test_data_dir = Path(r"c:\Documents\Research\Cancer2\Dataset\Test_IMAGES")

    # ---- Output ----
    # A subfolder is created automatically with a timestamp.
    output_base = Path(r"c:\Documents\Research\Cancer2\TEST_RESULTS")

    # ---- Model / data settings (must match training) ----
    model_name   = "ViT-Base-Patch16-224"
    image_size   = 224
    batch_size   = 16
    num_workers  = 4
    class_names  = ["Benign_calcified", "Benign_mass",
                    "Malignant_calcified", "Malignant_mass"]

    # ---- Test-Time Augmentation ----
    # tta_passes = 1  → standard inference (no augmentation)
    # tta_passes > 1  → average softmax probs over N augmented passes
    #                   (same augmentation pipeline as training)
    tta_passes = 1

    # ---- AMP ----
    use_amp = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def __init__(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_tag = self.model_path.parts[-3] if len(self.model_path.parts) >= 3 else "model"
        self.output_dir = self.output_base / f"TEST_{model_tag}_{timestamp}"
        (self.output_dir / "plots").mkdir(parents=True, exist_ok=True)
        (self.output_dir / "reports").mkdir(parents=True, exist_ok=True)


config = Config()


# ============================================================
# GAUSSIAN NOISE (identical to training)
# ============================================================
class GaussianNoise:
    def __init__(self, mean: float = 0.0, sigma: float = 0.01):
        self.mean  = mean
        self.sigma = sigma

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor + torch.randn_like(tensor) * self.sigma + self.mean


# ============================================================
# TRANSFORMS
# ============================================================
def get_test_transform(augment: bool = False) -> T.Compose:
    """
    augment=False  → clean resize + ImageNet normalisation (standard eval)
    augment=True   → same augmentation pipeline used during training (for TTA)
    """
    if augment:
        return T.Compose([
            T.Resize((config.image_size, config.image_size)),
            T.RandomAffine(degrees=15, translate=(0.06, 0.06), scale=(0.95, 1.05)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2),
            T.ToTensor(),
            T.RandomApply([GaussianNoise(mean=0.0, sigma=0.01)], p=0.2),
            T.RandomErasing(p=0.1, scale=(0.02, 0.06)),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return T.Compose([
        T.Resize((config.image_size, config.image_size)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


# ============================================================
# DATASET
# ============================================================
class MammogramDataset(Dataset):
    """
    Loads mammograms as grayscale then replicates to 3 channels —
    identical to the training pipeline in train_vit_balanced_partial.py.
    """
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels      = labels
        self.transform   = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img   = Image.open(self.image_paths[idx]).convert('L')          # grayscale
        img   = Image.merge('RGB', (img, img, img))                     # replicate → RGB
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx]


# ============================================================
# DATA LOADING
# ============================================================
def load_test_data():
    if config.use_csv:
        return _load_from_csvs()
    return _load_from_folder()


def _load_from_csvs():
    """
    Build 1408-image test set from the 4 CBIS-DDSM CSVs + archive(1)/jpeg.
    Each CSV row → 1 image (first filename before any semicolon).
    BENIGN_WITHOUT_CALLBACK is merged into the corresponding Benign class.
    """
    import pandas as pd

    class_map = {
        ("mass", "BENIGN"):                  "Benign_mass",
        ("mass", "MALIGNANT"):               "Malignant_mass",
        ("mass", "BENIGN_WITHOUT_CALLBACK"): "Benign_mass",
        ("calc", "BENIGN"):                  "Benign_calcified",
        ("calc", "MALIGNANT"):               "Malignant_calcified",
        ("calc", "BENIGN_WITHOUT_CALLBACK"): "Benign_calcified",
    }
    cls_to_idx = {c: i for i, c in enumerate(config.class_names)}

    csv_pairs = [
        (config.csv_mass_test,                                                          "mass"),
        (config.csv_mass_test.parent / "1.ROI-mass_test_with_images.csv",              "mass"),
        (config.csv_calc_test,                                                          "calc"),
        (config.csv_calc_test.parent / "4.ROI-calc_test_with_images.csv",              "calc"),
    ]

    print(f"\nLoading test data from CSVs + {config.jpeg_base}")
    image_paths, labels = [], []
    class_counts: dict = {}

    for csv_path, abn_type in csv_pairs:
        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            path_val = str(row["pathology"]).strip()
            cls = class_map.get((abn_type, path_val))
            if cls is None:
                continue
            uid = str(row["PID_Folder_concat"]).split("/")[-1].strip()
            img = str(row["image_names"]).split(";")[0].strip()
            full = config.jpeg_base / uid / img
            if full.exists():
                image_paths.append(full)
                labels.append(cls_to_idx[cls])
                class_counts[cls] = class_counts.get(cls, 0) + 1
            else:
                print(f"  WARNING: missing {full}")

    for cls in config.class_names:
        print(f"  {cls}: {class_counts.get(cls, 0)} images")
    print(f"\nTotal test images: {len(image_paths)}")
    if not image_paths:
        raise RuntimeError("No test images found via CSV loader.")
    return image_paths, labels


def _load_from_folder():
    """Fallback: load from class subfolders in test_data_dir."""
    print("\nLoading test data from:", config.test_data_dir)
    image_paths, labels = [], []
    for cls_idx, cls_name in enumerate(config.class_names):
        cls_dir = config.test_data_dir / cls_name
        if not cls_dir.exists():
            print(f"  WARNING: class folder not found — {cls_dir}")
            continue
        imgs = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png"))
        image_paths.extend(imgs)
        labels.extend([cls_idx] * len(imgs))
        print(f"  {cls_name}: {len(imgs)} images")
    print(f"\nTotal test images: {len(image_paths)}")
    if not image_paths:
        raise RuntimeError("No test images found — check test_data_dir in Config.")
    return image_paths, labels


# ============================================================
# HIERARCHICAL PREDICTION (identical to training)
# ============================================================
def hierarchical_predict(
    outputs_4class: torch.Tensor,
    binary_outputs: torch.Tensor,
) -> torch.Tensor:
    """
    Step 1: binary head → benign / malignant gate
    Step 2: 4-class head → subtype within that gate

    Class mapping:
      0 Benign_calcified  |  1 Benign_mass
      2 Malignant_calcified | 3 Malignant_mass
    """
    batch_size  = outputs_4class.size(0)
    predictions = torch.zeros(batch_size, dtype=torch.long, device=outputs_4class.device)

    binary_probs   = torch.softmax(binary_outputs, dim=1)
    is_benign      = binary_probs[:, 0] > binary_probs[:, 1]
    probs_4class   = torch.softmax(outputs_4class, dim=1)

    for i in range(batch_size):
        if is_benign[i]:
            predictions[i] = 0 if probs_4class[i, 0] > probs_4class[i, 1] else 1
        else:
            predictions[i] = 2 if probs_4class[i, 2] > probs_4class[i, 3] else 3

    return predictions


# ============================================================
# MODEL LOADING
# ============================================================
def load_model() -> nn.Module:
    print(f"\nLoading model from: {config.model_path}")
    if not config.model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {config.model_path}")

    # Use local cache if available, else download once
    _local = Path(r"c:\Documents\Research\Cancer2\VIT_New13_2\models")
    _base  = str(_local) if (_local / "config.json").exists() else "google/vit-base-patch16-224"
    model = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224",
        num_labels=len(config.class_names),
        ignore_mismatched_sizes=True,
    )

    # Replicate the EXACT head architecture from train_vit_balanced_partial.py
    model.classifier = nn.Sequential(
        nn.Dropout(0.45),
        nn.Linear(model.config.hidden_size, len(config.class_names)),
    )
    model.binary_classifier = nn.Sequential(
        nn.Dropout(0.45),
        nn.Linear(model.config.hidden_size, 2),
    )

    checkpoint = torch.load(config.model_path, map_location=config.device, weights_only=False)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)

    saved_epoch = checkpoint.get("epoch", "?")
    saved_f1    = checkpoint.get("val_f1", float("nan"))
    print(f"  Checkpoint epoch : {saved_epoch}")
    print(f"  Saved val F1     : {saved_f1:.4f}" if isinstance(saved_f1, float) else f"  Saved val F1: {saved_f1}")

    model.to(config.device)
    model.eval()
    print(f"  Model on         : {config.device}")
    return model


# ============================================================
# INFERENCE (single pass or multi-pass TTA)
# ============================================================
@torch.no_grad()
def run_inference(model: nn.Module, image_paths, labels):
    """
    Returns (all_labels, hierarchical_preds, flat_preds, all_probs_4class).

    If config.tta_passes > 1 the 4-class and binary softmax probabilities are
    averaged over N augmented forward passes before the hierarchical gate is
    applied.
    """
    use_tta = config.tta_passes > 1

    clean_transform = get_test_transform(augment=False)
    aug_transform   = get_test_transform(augment=True)

    def make_loader(transform):
        ds = MammogramDataset(image_paths, labels, transform=transform)
        return DataLoader(
            ds,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=config.num_workers,
            pin_memory=(config.device.type == "cuda"),
            persistent_workers=(config.num_workers > 0),
        )

    n_samples   = len(image_paths)
    n_cls       = len(config.class_names)
    sum_probs_4 = np.zeros((n_samples, n_cls), dtype=np.float64)
    sum_probs_b = np.zeros((n_samples, 2),     dtype=np.float64)
    all_labels  = np.empty(n_samples, dtype=np.int64)

    # Passes: first pass is always clean; extra passes use augmentation
    passes = config.tta_passes if use_tta else 1
    for pass_idx in range(passes):
        is_clean  = (pass_idx == 0) or not use_tta
        transform = clean_transform if is_clean else aug_transform
        loader    = make_loader(transform)

        desc = "Testing (clean)" if is_clean else f"TTA pass {pass_idx+1}/{passes}"
        offset = 0
        for images, lbls in tqdm(loader, desc=desc):
            images = images.to(config.device)
            bs     = images.size(0)

            if config.use_amp:
                with torch.amp.autocast("cuda"):
                    hs             = model.vit(images).last_hidden_state[:, 0]
                    out_4          = model.classifier(hs)
                    out_bin        = model.binary_classifier(hs)
            else:
                hs             = model.vit(images).last_hidden_state[:, 0]
                out_4          = model.classifier(hs)
                out_bin        = model.binary_classifier(hs)

            p4  = torch.softmax(out_4,   dim=1).cpu().numpy()
            pb  = torch.softmax(out_bin, dim=1).cpu().numpy()

            sum_probs_4[offset:offset + bs] += p4
            sum_probs_b[offset:offset + bs] += pb

            if pass_idx == 0:
                all_labels[offset:offset + bs] = lbls.numpy()

            offset += bs

    avg_probs_4 = sum_probs_4 / passes
    avg_probs_b = sum_probs_b / passes

    # Re-apply hierarchical gate on averaged probabilities
    p4_t  = torch.tensor(avg_probs_4, dtype=torch.float32)
    pb_t  = torch.tensor(avg_probs_b, dtype=torch.float32)

    # Reconstruct logit-like inputs for hierarchical_predict (probs work fine)
    hier_preds = hierarchical_predict(p4_t, pb_t).numpy()
    flat_preds = np.argmax(avg_probs_4, axis=1)

    return all_labels, hier_preds, flat_preds, avg_probs_4


# ============================================================
# METRICS
# ============================================================
def compute_metrics(y_true, y_pred, y_probs):
    acc  = accuracy_score(y_true, y_pred)
    prec_w = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec_w  = recall_score   (y_true, y_pred, average="weighted", zero_division=0)
    f1_w   = f1_score       (y_true, y_pred, average="weighted", zero_division=0)
    prec_m = precision_score(y_true, y_pred, average="macro",    zero_division=0)
    rec_m  = recall_score   (y_true, y_pred, average="macro",    zero_division=0)
    f1_m   = f1_score       (y_true, y_pred, average="macro",    zero_division=0)

    auc_macro    = None
    auc_weighted = None
    auc_per_cls  = {}
    try:
        y_bin        = label_binarize(y_true, classes=range(len(config.class_names)))
        auc_macro    = roc_auc_score(y_bin, y_probs, average="macro",    multi_class="ovr")
        auc_weighted = roc_auc_score(y_bin, y_probs, average="weighted", multi_class="ovr")
        for i, cls in enumerate(config.class_names):
            if y_bin[:, i].sum() > 0:
                auc_per_cls[cls] = float(roc_auc_score(y_bin[:, i], y_probs[:, i]))
    except Exception as exc:
        print(f"  WARNING: AUC computation failed — {exc}")

    cm          = confusion_matrix(y_true, y_pred)
    cls_report  = classification_report(
        y_true, y_pred,
        target_names=config.class_names,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy":           acc,
        "precision_weighted": prec_w,
        "recall_weighted":    rec_w,
        "f1_weighted":        f1_w,
        "precision_macro":    prec_m,
        "recall_macro":       rec_m,
        "f1_macro":           f1_m,
        "auc_macro":          float(auc_macro)    if auc_macro    is not None else None,
        "auc_weighted":       float(auc_weighted) if auc_weighted is not None else None,
        "auc_per_class":      auc_per_cls,
        "classification_report": cls_report,
        "confusion_matrix":   cm.tolist(),
    }


def print_metrics(metrics: dict, title: str = "Test Results"):
    print(f"\n{'='*60}")
    print(title)
    print(f"{'='*60}")
    print(f"  Accuracy          : {metrics['accuracy']:.4f}  ({metrics['accuracy']*100:.2f}%)")
    print(f"\n  Weighted metrics  :")
    print(f"    Precision        : {metrics['precision_weighted']:.4f}")
    print(f"    Recall           : {metrics['recall_weighted']:.4f}")
    print(f"    F1-Score         : {metrics['f1_weighted']:.4f}")
    print(f"\n  Macro metrics     :")
    print(f"    Precision        : {metrics['precision_macro']:.4f}")
    print(f"    Recall           : {metrics['recall_macro']:.4f}")
    print(f"    F1-Score         : {metrics['f1_macro']:.4f}")
    if metrics["auc_macro"] is not None:
        print(f"\n  ROC-AUC           :")
        print(f"    Macro            : {metrics['auc_macro']:.4f}")
        print(f"    Weighted         : {metrics['auc_weighted']:.4f}")
    print(f"\n  Per-class metrics :")
    for cls in config.class_names:
        r = metrics["classification_report"].get(cls, {})
        auc_str = f", AUC {metrics['auc_per_class'][cls]:.4f}" if cls in metrics["auc_per_class"] else ""
        print(f"    {cls:<28}  P {r.get('precision',0):.4f}  R {r.get('recall',0):.4f}  F1 {r.get('f1-score',0):.4f}  n={int(r.get('support',0))}{auc_str}")
    print(f"\n  Confusion matrix  :")
    cm = np.array(metrics["confusion_matrix"])
    # Header row
    header = "".join(f"{n[:8]:>10}" for n in config.class_names)
    print(f"{'':>10}{header}")
    for i, row in enumerate(cm):
        row_str = "".join(f"{v:>10}" for v in row)
        print(f"  {config.class_names[i][:8]:>8}{row_str}")
    # Benign↔malignant cross-confusion summary
    ben_pred_mal = int(cm[0, 2] + cm[0, 3] + cm[1, 2] + cm[1, 3])
    mal_pred_ben = int(cm[2, 0] + cm[2, 1] + cm[3, 0] + cm[3, 1])
    print(f"\n  Benign→Malignant errors  : {ben_pred_mal}")
    print(f"  Malignant→Benign errors  : {mal_pred_ben}")
    print(f"  Total cross-class errors : {ben_pred_mal + mal_pred_ben}")


# ============================================================
# PLOTS
# ============================================================
def plot_confusion_matrix(cm_array: np.ndarray, tag: str = "test"):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    short = [c.replace("_", "\n") for c in config.class_names]

    sns.heatmap(cm_array, annot=True, fmt="d", cmap="Blues",
                xticklabels=short, yticklabels=short,
                ax=axes[0], cbar_kws={"label": "Count"})
    axes[0].set_title("Confusion Matrix (Counts)", fontsize=13, fontweight="bold")
    axes[0].set_ylabel("True Label"); axes[0].set_xlabel("Predicted Label")

    cm_norm = cm_array.astype(float) / cm_array.sum(axis=1, keepdims=True).clip(1)
    sns.heatmap(cm_norm, annot=True, fmt=".2%", cmap="Blues",
                xticklabels=short, yticklabels=short,
                ax=axes[1], cbar_kws={"label": "Row %"})
    axes[1].set_title("Confusion Matrix (Normalised)", fontsize=13, fontweight="bold")
    axes[1].set_ylabel("True Label"); axes[1].set_xlabel("Predicted Label")

    plt.suptitle(f"Test Evaluation — {config.model_path.parts[-3] if len(config.model_path.parts) >= 3 else 'model'}",
                 fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = config.output_dir / "plots" / f"{tag}_confusion_matrix.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path.name}")


def plot_roc_curves(y_true, y_probs, tag: str = "test"):
    y_bin = label_binarize(y_true, classes=range(len(config.class_names)))
    fpr, tpr, roc_auc = {}, {}, {}
    colors = ["darkorange", "green", "red", "purple"]

    for i, cls in enumerate(config.class_names):
        if y_bin[:, i].sum() > 0:
            fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_probs[:, i])
            roc_auc[i] = roc_auc_score(y_bin[:, i], y_probs[:, i])

    if not fpr:
        print("  WARNING: No ROC curves to plot.")
        return

    all_fpr  = np.unique(np.concatenate([fpr[i] for i in fpr]))
    mean_tpr = sum(np.interp(all_fpr, fpr[i], tpr[i]) for i in fpr) / len(fpr)
    macro_auc = roc_auc_score(y_bin, y_probs, average="macro", multi_class="ovr")

    plt.figure(figsize=(10, 8))
    plt.plot(all_fpr, mean_tpr, "navy", linestyle="--", linewidth=2.5,
             label=f"Macro-average (AUC = {macro_auc:.3f})")
    for i, (cls, color) in enumerate(zip(config.class_names, colors)):
        if i in fpr:
            plt.plot(fpr[i], tpr[i], color=color, linewidth=1.8,
                     label=f"{cls} (AUC = {roc_auc[i]:.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    plt.xlim(0, 1); plt.ylim(0, 1.05)
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate",  fontsize=12)
    plt.title("ROC Curves — Test Set", fontsize=14, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = config.output_dir / "plots" / f"{tag}_roc_curves.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path.name}")


def plot_per_class_metrics(metrics: dict, tag: str = "test"):
    rep    = metrics["classification_report"]
    prec   = [rep[c]["precision"]  for c in config.class_names]
    rec    = [rep[c]["recall"]     for c in config.class_names]
    f1     = [rep[c]["f1-score"]   for c in config.class_names]
    aucs   = [metrics["auc_per_class"].get(c, 0.0) for c in config.class_names]

    x     = np.arange(len(config.class_names))
    w     = 0.2
    short = [c.replace("_", "\n") for c in config.class_names]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - 1.5*w, prec, w, label="Precision", color="steelblue")
    ax.bar(x - 0.5*w, rec,  w, label="Recall",    color="seagreen")
    ax.bar(x + 0.5*w, f1,   w, label="F1",        color="salmon")
    if any(aucs):
        ax.bar(x + 1.5*w, aucs, w, label="AUC",  color="mediumpurple")

    ax.set_xticks(x)
    ax.set_xticklabels(short, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Per-Class Performance — Test Set", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    path = config.output_dir / "plots" / f"{tag}_per_class_metrics.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path.name}")


# ============================================================
# REPORT SAVING
# ============================================================
def save_reports(metrics: dict, y_true, y_pred, flat_preds, n_tta: int):
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_tag   = config.model_path.parts[-3] if len(config.model_path.parts) >= 3 else "model"

    # ---- JSON ----
    json_data = {
        "model_path":        str(config.model_path),
        "test_data_dir":     str(config.test_data_dir),
        "timestamp":         timestamp,
        "tta_passes":        n_tta,
        "num_test_samples":  int(len(y_true)),
        "flat_accuracy":     float(accuracy_score(y_true, flat_preds)),
        "hierarchical_accuracy": float(metrics["accuracy"]),
        "metrics":           metrics,
    }
    json_path = config.output_dir / "reports" / f"test_report_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=4)
    print(f"  Saved: {json_path.name}")

    # ---- TXT ----
    txt_path = config.output_dir / "reports" / f"test_report_{timestamp}.txt"
    cm       = np.array(metrics["confusion_matrix"])
    ben_mal  = int(cm[0,2]+cm[0,3]+cm[1,2]+cm[1,3])
    mal_ben  = int(cm[2,0]+cm[2,1]+cm[3,0]+cm[3,1])

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("="*60 + "\n")
        f.write("ViT Dual-Head — Test Set Evaluation Report\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model        : {model_tag}\n")
        f.write(f"Checkpoint   : {config.model_path}\n")
        f.write(f"Test data    : {config.test_data_dir}\n")
        f.write(f"Evaluated    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Samples      : {len(y_true)}\n")
        f.write(f"TTA passes   : {n_tta}\n\n")
        f.write(f"Flat accuracy       : {accuracy_score(y_true, flat_preds):.4f}\n")
        f.write(f"Hierarchical accuracy: {metrics['accuracy']:.4f}\n\n")
        f.write("Overall Metrics:\n")
        f.write(f"  Accuracy     : {metrics['accuracy']:.4f}\n\n")
        f.write("Weighted Metrics:\n")
        f.write(f"  Precision    : {metrics['precision_weighted']:.4f}\n")
        f.write(f"  Recall       : {metrics['recall_weighted']:.4f}\n")
        f.write(f"  F1-Score     : {metrics['f1_weighted']:.4f}\n\n")
        f.write("Macro Metrics:\n")
        f.write(f"  Precision    : {metrics['precision_macro']:.4f}\n")
        f.write(f"  Recall       : {metrics['recall_macro']:.4f}\n")
        f.write(f"  F1-Score     : {metrics['f1_macro']:.4f}\n\n")
        if metrics["auc_macro"] is not None:
            f.write("ROC-AUC:\n")
            f.write(f"  Macro        : {metrics['auc_macro']:.4f}\n")
            f.write(f"  Weighted     : {metrics['auc_weighted']:.4f}\n\n")
        f.write("Per-Class:\n")
        for cls in config.class_names:
            r   = metrics["classification_report"].get(cls, {})
            auc = metrics["auc_per_class"].get(cls)
            f.write(f"\n  {cls}:\n")
            f.write(f"    Precision  : {r.get('precision',0):.4f}\n")
            f.write(f"    Recall     : {r.get('recall',0):.4f}\n")
            f.write(f"    F1-Score   : {r.get('f1-score',0):.4f}\n")
            if auc is not None:
                f.write(f"    AUC        : {auc:.4f}\n")
            f.write(f"    Support    : {int(r.get('support',0))}\n")
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm) + "\n\n")
        f.write(f"Benign→Malignant errors  : {ben_mal}\n")
        f.write(f"Malignant→Benign errors  : {mal_ben}\n")
        f.write(f"Total cross-class errors : {ben_mal + mal_ben}\n")
    print(f"  Saved: {txt_path.name}")

    # ---- CSV ----
    csv_path = config.output_dir / "reports" / f"test_metrics_{timestamp}.csv"
    rows = []
    for cls in config.class_names:
        r = metrics["classification_report"].get(cls, {})
        rows.append({
            "Class":     cls,
            "Precision": round(r.get("precision", 0), 4),
            "Recall":    round(r.get("recall",    0), 4),
            "F1-Score":  round(r.get("f1-score",  0), 4),
            "AUC":       round(metrics["auc_per_class"].get(cls, float("nan")), 4),
            "Support":   int(r.get("support", 0)),
        })
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"  Saved: {csv_path.name}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("="*60)
    print("ViT Dual-Head — Test Evaluation")
    print("="*60)
    print(f"Device      : {config.device}")
    print(f"CUDA        : {torch.cuda.is_available()}")
    print(f"Checkpoint  : {config.model_path}")
    print(f"Test data   : {config.test_data_dir}")
    print(f"Output dir  : {config.output_dir}")
    print(f"TTA passes  : {config.tta_passes}")

    # 1. Load data
    image_paths, labels = load_test_data()

    # 2. Load model
    model = load_model()

    # 3. Inference
    print("\n" + "="*60)
    if config.tta_passes > 1:
        print(f"Running TTA inference ({config.tta_passes} passes) …")
    else:
        print("Running standard inference …")
    print("="*60)

    y_true, hier_preds, flat_preds, y_probs = run_inference(model, image_paths, labels)

    # 4. Flat vs hierarchical comparison
    flat_acc = accuracy_score(y_true, flat_preds)
    hier_acc = accuracy_score(y_true, hier_preds)
    print(f"\n{'='*60}")
    print("Prediction method comparison:")
    print(f"  Flat argmax accuracy   : {flat_acc:.4f}  ({100*flat_acc:.2f}%)")
    print(f"  Hierarchical accuracy  : {hier_acc:.4f}  ({100*hier_acc:.2f}%)")
    print(f"  Difference             : {flat_acc - hier_acc:+.4f}  ({100*(flat_acc-hier_acc):+.2f}%)")
    print(f"{'='*60}")

    # 5. Metrics
    metrics = compute_metrics(y_true, hier_preds, y_probs)
    print_metrics(metrics, title="Test Results (hierarchical inference)")

    # 6. Plots
    print("\n" + "="*60)
    print("Generating plots …")
    print("="*60)
    plot_confusion_matrix(np.array(metrics["confusion_matrix"]))
    plot_per_class_metrics(metrics)
    if y_probs is not None:
        plot_roc_curves(y_true, y_probs)

    # 7. Reports
    print("\n" + "="*60)
    print("Saving reports …")
    print("="*60)
    save_reports(metrics, y_true, hier_preds, flat_preds, config.tta_passes)

    print("\n" + "="*60)
    print("Evaluation complete!")
    print(f"  Hierarchical accuracy : {hier_acc*100:.2f}%")
    print(f"  F1 macro              : {metrics['f1_macro']:.4f}")
    if metrics["auc_macro"] is not None:
        print(f"  AUC macro             : {metrics['auc_macro']:.4f}")
    print(f"\n  Results in: {config.output_dir}")
    print("="*60)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
