import warnings
warnings.filterwarnings('ignore', message='h5py is running against HDF5')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision.transforms.v2 as T
from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime
import os
from transformers import ViTForImageClassification, ViTConfig

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Enable cuDNN auto-tuner for faster convolutions
torch.backends.cudnn.benchmark = True

# ========================================================================
# VIT_New13 - ANTI-OVERFITTING REDESIGN
# ========================================================================
# VIT_New12 Results: 71% val acc but 25.9% overfitting gap (train 97%)
# 318 benign↔malignant errors (worse than VIT_New9's 220)
# Root cause: too much capacity (4 blocks unfrozen) for 6.4K samples
#
# Changes from VIT_New12:
# 1. Unfreeze only 2 blocks (10-11) instead of 4 → cuts trainable params ~50%
# 2. Dropout increased to 0.45 (6.4K samples needs stronger regularization)
# 3. Weight decay increased to 0.04 (balanced between 0.02 and 0.08)
# 4. Stronger augmentation: 15° rotation, ColorJitter, RandomErasing
# 5. Phase 2 reduced to 80 epochs, patience 30 (val loss bottomed at ep 27)
# 6. Binary loss weight 0.35 (was 0.25), confusion penalty 0.05 (was 0.15)
# 7. Binary head label smoothing 0.05 (was 0.1, lighter for 2-class task)
#
# All VIT_New12 bug fixes retained:
#   - Binary head trained in Phase 1 (positive logic freeze)
#   - Validation loss = 4-class only (no confusion penalty)
#   - Dual accuracy reporting (flat vs hierarchical)
#
# Expected Outcomes:
#   - Overfitting gap:           <12% (down from 25.9%)
#   - Hierarchical accuracy:     73-76% (better binary routing)
#   - Benign↔malignant errors:   <200 (down from 318)
#   - AUC:                       ~0.90 (maintained)
# ========================================================================

# ========================================================================
# FOCAL LOSS - Focuses on hard benign/malignant cases
# ========================================================================
class FocalLoss(nn.Module):
    """Focal Loss to handle hard benign/malignant classification"""
    def __init__(self, alpha=1.0, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        self.label_smoothing = label_smoothing
        
    def forward(self, inputs, targets):
        # Apply label smoothing if specified
        if self.label_smoothing > 0:
            num_classes = inputs.size(-1)
            with torch.no_grad():
                true_dist = torch.zeros_like(inputs)
                true_dist.fill_(self.label_smoothing / (num_classes - 1))
                true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.label_smoothing)
            targets_smooth = true_dist
            ce_loss = -(targets_smooth * torch.nn.functional.log_softmax(inputs, dim=-1)).sum(dim=-1)
            if self.weight is not None:
                ce_loss = ce_loss * self.weight[targets]
        else:
            ce_loss = torch.nn.functional.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

def benign_malignant_confusion_penalty(outputs, labels):
    """Extra penalty for confusing benign (0,1) with malignant (2,3)"""
    probs = torch.nn.functional.softmax(outputs, dim=1)
    
    # For benign samples (0,1), penalize malignant predictions (2,3)
    benign_mask = (labels < 2).float().unsqueeze(1)
    benign_malignant_penalty = (probs[:, 2:] * benign_mask).sum()
    
    # For malignant samples (2,3), penalize benign predictions (0,1)
    malignant_mask = (labels >= 2).float().unsqueeze(1)
    malignant_benign_penalty = (probs[:, :2] * malignant_mask).sum()
    
    return (benign_malignant_penalty + malignant_benign_penalty) / labels.size(0)

def hierarchical_predict(outputs_4class, binary_outputs):
    """
    Hierarchical inference: Use binary head to decide benign/malignant first,
    then use 4-class head to decide subtype.
    
    Mapping:
      0: Benign_calcified
      1: Benign_mass
      2: Malignant_calcified
      3: Malignant_mass
    """
    batch_size = outputs_4class.size(0)
    predictions = torch.zeros(batch_size, dtype=torch.long, device=outputs_4class.device)
    
    # Step 1: Binary decision (benign vs malignant)
    binary_probs = torch.softmax(binary_outputs, dim=1)
    is_benign = binary_probs[:, 0] > binary_probs[:, 1]  # True if benign
    
    # Step 2: For each sample, choose between appropriate subtypes
    probs_4class = torch.softmax(outputs_4class, dim=1)
    
    for i in range(batch_size):
        if is_benign[i]:
            # Choose between Benign_calcified (0) and Benign_mass (1)
            if probs_4class[i, 0] > probs_4class[i, 1]:
                predictions[i] = 0
            else:
                predictions[i] = 1
        else:
            # Choose between Malignant_calcified (2) and Malignant_mass (3)
            if probs_4class[i, 2] > probs_4class[i, 3]:
                predictions[i] = 2
            else:
                predictions[i] = 3
    
    return predictions

# Configuration
class Config:
    """
    ========================================================================
    COMPLETE TRAINING HYPERPARAMETERS SPECIFICATION
    ========================================================================
    This configuration class contains ALL hyperparameters used for training.
    For Q1 Journal submission - ensures full reproducibility and transparency.
    
    Model Architecture:
    - Base: Vision Transformer (ViT-Base-Patch16-224)
    - Pretrained on: ImageNet-21k → ImageNet-1k
    - Input size: 224×224×3 (RGB)
    - Patch size: 16×16
    - Hidden dim: 768
    - Attention heads: 12
    - Transformer layers: 12
    - MLP dim: 3072
    
    Training Strategy: Two-Phase Partial Fine-tuning
    ========================================================================
    """
    data_dir = Path(r"c:\Documents\Research\Cancer2\Dataset\Balanced_plus_Augment2")
    output_dir = Path(r"c:\Documents\Research\Cancer2\VIT_New13_2")
    model_name = "ViT-Base-Patch16-224"
    
    # Training hyperparameters - Two-phase strategy with partial fine-tuning
    # Phase 1: Head-only training (freeze all transformer blocks)
    phase1_epochs = 50
    phase1_lr = 5e-5
    
    # Phase 2: Partial fine-tuning (unfreeze last 2 transformer blocks + head)
    phase2_epochs = 150
    phase2_lr = 2e-5  # Higher LR for better convergence

    total_epochs = phase1_epochs + phase2_epochs
    batch_size = 16 
    weight_decay = 0.04  # Stronger regularization for small dataset (6.4K samples)
    val_split = 0.2  # Increased from 0.05 for more robust validation
    
    # Learning rate scheduler (CosineAnnealingLR)
    use_cosine_scheduler = True
    
    # Early stopping (val loss bottomed at ~epoch 27 of Phase 2 in New12)
    early_stopping_patience = 30  # Tighter - New12 showed no gains past epoch 30
    
    # Performance optimizations
    num_workers = 4
    use_amp = True  # Mixed precision training
    
    # Image settings
    image_size = 224  # ViT uses 224x224 input
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Class names
    class_names = ["Benign_calcified", "Benign_mass", "Malignant_calcified", "Malignant_mass"]
    
    def __init__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "reports").mkdir(exist_ok=True)
        (self.output_dir / "plots").mkdir(exist_ok=True)
        (self.output_dir / "models").mkdir(exist_ok=True)

config = Config()

# Custom Dataset
class MammogramDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # Load as grayscale (L mode) since mammograms are single-channel
        image = Image.open(img_path).convert('L')
        # Convert to RGB by replicating grayscale channel 3 times
        # This preserves grayscale nature while meeting ViT's 3-channel input requirement
        image = Image.merge('RGB', (image, image, image))
        
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        
        return image, label

# Load and prepare data
def load_data():
    print("\nLoading balanced data...")
    image_paths = []
    labels = []
    
    for idx, class_name in enumerate(config.class_names):
        class_dir = config.data_dir / class_name
        class_images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        
        print(f"{class_name}: {len(class_images)} images")
        
        image_paths.extend(class_images)
        labels.extend([idx] * len(class_images))
    
    print(f"\nTotal images: {len(image_paths)}")
    
    # Convert to numpy arrays
    image_paths = np.array(image_paths)
    labels = np.array(labels)
    
    # Split data: train and val only
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, 
        test_size=config.val_split, 
        random_state=42, 
        stratify=labels
    )
    
    print(f"\nData split:")
    print(f"Train: {len(train_paths)} images")
    print(f"Val: {len(val_paths)} images")
    
    # Print class distribution and calculate class weights
    for split_name, split_labels in [("Train", train_labels), ("Val", val_labels)]:
        print(f"\n{split_name} distribution:")
        for idx, class_name in enumerate(config.class_names):
            count = np.sum(split_labels == idx)
            print(f"  {class_name}: {count}")
    
    # Calculate class weights for imbalanced data (inverse frequency)
    class_counts = np.bincount(train_labels)
    total_samples = len(train_labels)
    class_weights = total_samples / (len(class_counts) * class_counts)
    class_weights = torch.FloatTensor(class_weights)
    
    print(f"\nClass weights (to handle imbalance):")
    for idx, class_name in enumerate(config.class_names):
        print(f"  {class_name}: {class_weights[idx]:.4f}")
    
    return (train_paths, train_labels), (val_paths, val_labels), class_weights

# Custom Gaussian Noise Transform
class GaussianNoise:
    """Add Gaussian noise to image - simulates scanner variability"""
    def __init__(self, mean=0.0, sigma=0.01):
        self.mean = mean
        self.sigma = sigma
    
    def __call__(self, tensor):
        noise = torch.randn_like(tensor) * self.sigma + self.mean
        return tensor + noise

# Medical-aware data augmentation - preserves anatomical features
def get_transforms(augment=False):
    """
    Augmentation strategy optimized for mammogram classification:
    - Preserves mass boundaries (benign/malignant)
    - Maintains calcification details (no aggressive cropping)
    - Simulates scanner/acquisition variability without distortion
    
    Works for ALL FOUR CLASSES:
    ✓ Benign_mass: Shape preserved, boundaries intact
    ✓ Malignant_mass: Irregular edges preserved, spiculations intact
    ✓ Benign_calcified: Calcifications not cropped, contrast unchanged
    ✓ Malignant_calcified: Fine details preserved, micro-calcifications intact
    """
    if augment:
        return T.Compose([
            # Ensure ViT-compatible size
            T.Resize((config.image_size, config.image_size)),

            # Stronger geometry variation (was 8° — too conservative)
            T.RandomAffine(
                degrees=15,                # increased rotation
                translate=(0.06, 0.06),    # slightly more shift
                scale=(0.95, 1.05)         # slightly more zoom
            ),

            # Breast left-right symmetry
            T.RandomHorizontalFlip(p=0.5),

            # Brightness/contrast variation (simulates different imaging conditions)
            T.ColorJitter(brightness=0.2, contrast=0.2),

            T.ToTensor(),
            
            # Very mild noise (scanner variability)
            T.RandomApply(
                [GaussianNoise(mean=0.0, sigma=0.01)],
                p=0.2
            ),

            # Random erasing (forces model to use global context, not just local patches)
            T.RandomErasing(p=0.1, scale=(0.02, 0.06)),

            # ImageNet normalization (ViT pretrained expects this)
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        return T.Compose([
            T.Resize((config.image_size, config.image_size)),
            T.ToTensor(),
            # ImageNet normalization (ViT pretrained expects this)
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

# Create data loaders
def create_dataloaders(train_data, val_data):
    train_paths, train_labels = train_data
    val_paths, val_labels = val_data
    
    train_dataset = MammogramDataset(train_paths, train_labels, transform=get_transforms(augment=True))
    val_dataset = MammogramDataset(val_paths, val_labels, transform=get_transforms(augment=False))
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.batch_size, 
        shuffle=True, 
        num_workers=config.num_workers,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True if config.num_workers > 0 else False
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.batch_size, 
        shuffle=False, 
        num_workers=config.num_workers,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True if config.num_workers > 0 else False
    )
    
    return train_loader, val_loader

# Training function with mixed precision and auxiliary binary loss
def train_epoch(model, train_loader, criterion, optimizer, device, use_amp=True, binary_criterion=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device).long()
        
        # Convert 4-class labels to binary (benign=0, malignant=1)
        # Classes 0,1 (Benign_calcified, Benign_mass) -> 0
        # Classes 2,3 (Malignant_calcified, Malignant_mass) -> 1
        binary_labels = (labels >= 2).long()
        
        optimizer.zero_grad()
        
        if use_amp:
            with torch.amp.autocast('cuda'):
                # Get hidden states from ViT backbone
                vit_outputs = model.vit(images)
                hidden_states = vit_outputs.last_hidden_state[:, 0]  # CLS token
                
                # Main 4-class output
                outputs = model.classifier(hidden_states)
                loss_4class = criterion(outputs, labels)
                
                # Auxiliary binary output (benign vs malignant)
                binary_outputs = model.binary_classifier(hidden_states)
                loss_binary = binary_criterion(binary_outputs, binary_labels)
                
                # Confusion penalty (explicit benign/malignant penalty)
                loss_confusion = benign_malignant_confusion_penalty(outputs, labels)
                
                # Combined loss: 60% 4-class + 35% binary + 5% confusion penalty
                # Stronger binary signal for better benign/malignant routing
                loss = 0.6 * loss_4class + 0.35 * loss_binary + 0.05 * loss_confusion
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            # Get hidden states from ViT backbone
            vit_outputs = model.vit(images)
            hidden_states = vit_outputs.last_hidden_state[:, 0]  # CLS token
            
            # Main 4-class output
            outputs = model.classifier(hidden_states)
            loss_4class = criterion(outputs, labels)
            
            # Auxiliary binary output (benign vs malignant)
            binary_outputs = model.binary_classifier(hidden_states)
            loss_binary = binary_criterion(binary_outputs, binary_labels)
            
            # Confusion penalty
            loss_confusion = benign_malignant_confusion_penalty(outputs, labels)
            
            # Combined loss: stronger binary signal
            loss = 0.6 * loss_4class + 0.35 * loss_binary + 0.05 * loss_confusion
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item()
        
        # Use hierarchical prediction instead of flat argmax
        predicted = hierarchical_predict(outputs, binary_outputs)
        
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item(), 'acc': 100 * correct / total})
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

# Validation function with mixed precision and auxiliary binary loss
def validate(model, val_loader, criterion, device, use_amp=True, return_probs=False, binary_criterion=None):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_flat_preds = []  # Track flat argmax predictions for comparison
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device).long()
            
            # Convert to binary labels
            binary_labels = (labels >= 2).long()
            
            if use_amp:
                with torch.amp.autocast('cuda'):
                    # Get hidden states
                    vit_outputs = model.vit(images)
                    hidden_states = vit_outputs.last_hidden_state[:, 0]
                    
                    # Main 4-class output
                    outputs = model.classifier(hidden_states)
                    loss_4class = criterion(outputs, labels)
                    
                    # Auxiliary binary output
                    binary_outputs = model.binary_classifier(hidden_states)
                    loss_binary = binary_criterion(binary_outputs, binary_labels)
                    
                    # VALIDATION: No confusion penalty (training-only regularization)
                    loss = loss_4class
            else:
                # Get hidden states
                vit_outputs = model.vit(images)
                hidden_states = vit_outputs.last_hidden_state[:, 0]
                
                # Main 4-class output
                outputs = model.classifier(hidden_states)
                loss_4class = criterion(outputs, labels)
                
                # Auxiliary binary output
                binary_outputs = model.binary_classifier(hidden_states)
                loss_binary = binary_criterion(binary_outputs, binary_labels)
                
                # VALIDATION: No confusion penalty (training-only regularization)
                loss = loss_4class
            
            running_loss += loss.item()
            
            # Get probabilities for ROC-AUC
            probs = torch.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())
            
            # Use hierarchical prediction instead of flat argmax
            predicted = hierarchical_predict(outputs, binary_outputs)
            all_preds.extend(predicted.cpu().numpy())
            
            # Also track flat argmax for comparison
            flat_predicted = torch.argmax(outputs, dim=1)
            all_flat_preds.extend(flat_predicted.cpu().numpy())
            
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
    
    epoch_loss = running_loss / len(val_loader)
    all_preds = np.array(all_preds)
    all_flat_preds = np.array(all_flat_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Print comparison: Flat vs Hierarchical accuracy
    flat_acc = accuracy_score(all_labels, all_flat_preds)
    hier_acc = accuracy_score(all_labels, all_preds)
    print(f"\n{'='*60}")
    print(f"Prediction Method Comparison:")
    print(f"  Flat Argmax Accuracy:        {flat_acc:.4f} ({100*flat_acc:.2f}%)")
    print(f"  Hierarchical Accuracy:       {hier_acc:.4f} ({100*hier_acc:.2f}%)")
    print(f"  Difference:                  {flat_acc - hier_acc:+.4f} ({100*(flat_acc - hier_acc):+.2f}%)")
    print(f"{'='*60}\n")
    
    if return_probs:
        return epoch_loss, all_preds, all_labels, all_probs
    return epoch_loss, all_preds, all_labels

# Generate comprehensive report
def generate_report(y_true, y_pred, split_name, y_probs=None, epoch=None):
    print(f"\n{'='*60}")
    print(f"{split_name} Results" + (f" - Epoch {epoch}" if epoch else ""))
    print(f"{'='*60}")
    
    accuracy = accuracy_score(y_true, y_pred)
    
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    # Calculate ROC-AUC scores if probabilities are provided
    auc_macro = None
    auc_weighted = None
    auc_per_class = {}
    if y_probs is not None:
        try:
            # Binarize labels for multi-class ROC-AUC
            y_true_bin = label_binarize(y_true, classes=range(len(config.class_names)))
            
            # Macro-average AUC
            auc_macro = roc_auc_score(y_true_bin, y_probs, average='macro', multi_class='ovr')
            
            # Weighted-average AUC
            auc_weighted = roc_auc_score(y_true_bin, y_probs, average='weighted', multi_class='ovr')
            
            # Per-class AUC
            for idx, class_name in enumerate(config.class_names):
                if np.sum(y_true_bin[:, idx]) > 0:  # Check if class exists in true labels
                    auc_per_class[class_name] = roc_auc_score(y_true_bin[:, idx], y_probs[:, idx])
        except Exception as e:
            print(f"Warning: Could not calculate ROC-AUC scores: {e}")
    
    print(f"\nOverall Metrics:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"\nWeighted Metrics:")
    print(f"  Precision: {precision_weighted:.4f}")
    print(f"  Recall: {recall_weighted:.4f}")
    print(f"  F1-Score: {f1_weighted:.4f}")
    print(f"\nMacro Metrics:")
    print(f"  Precision: {precision_macro:.4f}")
    print(f"  Recall: {recall_macro:.4f}")
    print(f"  F1-Score: {f1_macro:.4f}")
    
    # Print ROC-AUC scores if available
    if auc_macro is not None:
        print(f"\nROC-AUC Scores:")
        print(f"  Macro-Average AUC: {auc_macro:.4f}")
        print(f"  Weighted-Average AUC: {auc_weighted:.4f}")
    
    print(f"\nPer-Class Metrics:")
    report_dict = classification_report(y_true, y_pred, 
                                       target_names=config.class_names, 
                                       output_dict=True, 
                                       zero_division=0)
    
    for class_name in config.class_names:
        if class_name in report_dict:
            print(f"\n  {class_name}:")
            print(f"    Precision: {report_dict[class_name]['precision']:.4f}")
            print(f"    Recall: {report_dict[class_name]['recall']:.4f}")
            print(f"    F1-Score: {report_dict[class_name]['f1-score']:.4f}")
            if class_name in auc_per_class:
                print(f"    AUC: {auc_per_class[class_name]:.4f}")
            print(f"    Support: {int(report_dict[class_name]['support'])}")
    
    cm = confusion_matrix(y_true, y_pred)
    print(f"\nConfusion Matrix:")
    print(cm)
    
    return {
        'accuracy': accuracy,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'auc_macro': float(auc_macro) if auc_macro is not None else None,
        'auc_weighted': float(auc_weighted) if auc_weighted is not None else None,
        'auc_per_class': {k: float(v) for k, v in auc_per_class.items()},
        'classification_report': report_dict,
        'confusion_matrix': cm.tolist()
    }

# Save confusion matrix plot
def plot_confusion_matrix(cm, split_name, epoch=None):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=config.class_names, 
                yticklabels=config.class_names)
    plt.title(f'Confusion Matrix - {split_name}' + (f' (Epoch {epoch})' if epoch else ''))
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    filename = f"confusion_matrix_{split_name.lower()}"
    if epoch:
        filename += f"_epoch_{epoch}"
    filename += ".png"
    
    plt.savefig(config.output_dir / "plots" / filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix plot: {filename}")

# Plot ROC curves
def plot_roc_curves(y_true, y_probs, split_name):
    """Plot ROC curves for all classes and macro-average"""
    # Binarize labels
    y_true_bin = label_binarize(y_true, classes=range(len(config.class_names)))
    
    # Compute ROC curve and AUC for each class
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    
    for i, class_name in enumerate(config.class_names):
        if np.sum(y_true_bin[:, i]) > 0:  # Check if class exists
            fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_probs[:, i])
            roc_auc[i] = roc_auc_score(y_true_bin[:, i], y_probs[:, i])
    
    # Compute macro-average ROC curve
    all_fpr = np.unique(np.concatenate([fpr[i] for i in fpr.keys()]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in fpr.keys():
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= len(fpr)
    fpr["macro"] = all_fpr
    tpr["macro"] = mean_tpr
    roc_auc["macro"] = roc_auc_score(y_true_bin, y_probs, average='macro', multi_class='ovr')
    
    # Plot all ROC curves
    plt.figure(figsize=(12, 10))
    
    # Plot macro-average
    plt.plot(fpr["macro"], tpr["macro"],
             label=f'Macro-Average (AUC = {roc_auc["macro"]:.3f})',
             color='navy', linestyle='--', linewidth=3)
    
    # Plot per-class curves
    colors = ['darkorange', 'green', 'red', 'purple']
    for i, (class_name, color) in enumerate(zip(config.class_names, colors)):
        if i in fpr:
            plt.plot(fpr[i], tpr[i], color=color, linewidth=2,
                     label=f'{class_name} (AUC = {roc_auc[i]:.3f})')
    
    # Plot diagonal
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curves - {split_name}', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    filename = f"roc_curves_{split_name.lower()}.png"
    plt.savefig(config.output_dir / "plots" / filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved ROC curves plot: {filename}")

# Save metrics plot
def plot_training_history(history):
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss')
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='Train Accuracy')
    axes[0, 1].plot(epochs, history['val_acc'], 'r-', label='Val Accuracy')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    axes[1, 0].plot(epochs, history['val_f1'], 'g-', label='Val F1-Score')
    axes[1, 0].set_title('Validation F1-Score')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1-Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    axes[1, 1].plot(epochs, history['val_precision'], 'c-', label='Val Precision')
    axes[1, 1].plot(epochs, history['val_recall'], 'm-', label='Val Recall')
    axes[1, 1].set_title('Validation Precision and Recall')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.savefig(config.output_dir / "plots" / "training_history.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved training history plot")

# Save report to file
def save_report_to_file(report_data, split_name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    json_path = config.output_dir / "reports" / f"{split_name.lower()}_report_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(report_data, f, indent=4)
    print(f"Saved JSON report: {json_path.name}")
    
    txt_path = config.output_dir / "reports" / f"{split_name.lower()}_report_{timestamp}.txt"
    with open(txt_path, 'w') as f:
        f.write(f"{split_name} Classification Report\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"Overall Metrics:\n")
        f.write(f"  Accuracy: {report_data['accuracy']:.4f}\n\n")
        f.write(f"Weighted Metrics:\n")
        f.write(f"  Precision: {report_data['precision_weighted']:.4f}\n")
        f.write(f"  Recall: {report_data['recall_weighted']:.4f}\n")
        f.write(f"  F1-Score: {report_data['f1_weighted']:.4f}\n\n")
        f.write(f"Macro Metrics:\n")
        f.write(f"  Precision: {report_data['precision_macro']:.4f}\n")
        f.write(f"  Recall: {report_data['recall_macro']:.4f}\n")
        f.write(f"  F1-Score: {report_data['f1_macro']:.4f}\n\n")
        f.write(f"Per-Class Metrics:\n")
        
        for class_name in config.class_names:
            if class_name in report_data['classification_report']:
                cls_data = report_data['classification_report'][class_name]
                f.write(f"\n  {class_name}:\n")
                f.write(f"    Precision: {cls_data['precision']:.4f}\n")
                f.write(f"    Recall: {cls_data['recall']:.4f}\n")
                f.write(f"    F1-Score: {cls_data['f1-score']:.4f}\n")
                f.write(f"    Support: {int(cls_data['support'])}\n")
        
        f.write(f"\nConfusion Matrix:\n")
        cm = np.array(report_data['confusion_matrix'])
        f.write(str(cm))
    
    print(f"Saved text report: {txt_path.name}")
    
    csv_path = config.output_dir / "reports" / f"{split_name.lower()}_metrics_{timestamp}.csv"
    metrics_data = []
    for class_name in config.class_names:
        if class_name in report_data['classification_report']:
            cls_data = report_data['classification_report'][class_name]
            metrics_data.append({
                'Class': class_name,
                'Precision': cls_data['precision'],
                'Recall': cls_data['recall'],
                'F1-Score': cls_data['f1-score'],
                'Support': int(cls_data['support'])
            })
    
    df = pd.DataFrame(metrics_data)
    df.to_csv(csv_path, index=False)
    print(f"Saved CSV metrics: {csv_path.name}")

# Main training function
def main():
    print(f"Using device: {config.device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    print("="*60)
    print("ViT Balanced Training with Partial Fine-tuning")
    print("="*60)
    
    # Load balanced data
    train_data, val_data, class_weights = load_data()
    class_weights = class_weights.to(config.device)
    
    # Load ViT model
    print("\nLoading ViT-Base-Patch16-224 model...")
    model = ViTForImageClassification.from_pretrained(
        'google/vit-base-patch16-224',
        num_labels=len(config.class_names),
        ignore_mismatched_sizes=True
    )
    
    # Moderate dropout to combat overfitting without collapsing training
    model.classifier = nn.Sequential(
        nn.Dropout(0.45),  # Stronger dropout for small dataset (6.4K samples)
        nn.Linear(model.config.hidden_size, len(config.class_names))
    )
    
    # Add auxiliary binary classifier for benign vs malignant (THE REAL CHALLENGE)
    # Classes 0,1 = Benign (calcified, mass), Classes 2,3 = Malignant (calcified, mass)
    model.binary_classifier = nn.Sequential(
        nn.Dropout(0.45),  # Match main classifier dropout
        nn.Linear(model.config.hidden_size, 2)  # Binary: Benign vs Malignant
    )
    
    model = model.to(config.device)
    print(f"Model loaded: {config.model_name}")
    print(f"Input size: {config.image_size}x{config.image_size}")
    print(f"Dual-head architecture: 4-class + binary (benign/malignant)")
    print(f"Auxiliary loss targets the clinical bottleneck")
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader = create_dataloaders(train_data, val_data)
    
    # PHASE 1: Head-only training (freeze all transformer blocks)
    print("\n" + "="*60)
    print("PHASE 1: Training Classification Head Only")
    print("="*60)
    print(f"Freezing ALL 12 transformer blocks...")
    
    # Freeze all parameters except BOTH classifiers
    for name, param in model.named_parameters():
        if 'classifier' in name or 'binary_classifier' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    # ========================================================================
    # LOSS FUNCTION: Focal Loss + Binary Auxiliary Loss + Confusion Penalty
    # ========================================================================
    # This is the TRAINING LOSS used for backpropagation and optimization.
    # 
    # Components:
    # 1. Primary Loss: 4-class Focal Loss (gamma=2.0) with class weights and label smoothing
    #    - Focal Loss focuses on hard-to-classify benign/malignant cases
    #    - Down-weights easy examples, forces learning on difficult boundaries
    # 2. Auxiliary Loss: Binary Focal Loss for benign vs malignant (THE BOTTLENECK)
    # 3. Confusion Penalty: Explicit penalty for benign↔malignant misclassifications
    # 4. Combined: 0.6 * primary + 0.25 * auxiliary + 0.15 * confusion_penalty
    #
    # Rationale: Benign/malignant distinction is the clinical challenge.
    # Triple-attack: Focal loss for hard cases + binary auxiliary + confusion penalty
    # ========================================================================
    criterion = FocalLoss(alpha=1.0, gamma=2.0, weight=class_weights, label_smoothing=0.1)
    binary_criterion = FocalLoss(alpha=1.0, gamma=2.0, label_smoothing=0.05)  # Lighter smoothing for 2-class task
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                           lr=config.phase1_lr, weight_decay=config.weight_decay)
    
    # Learning rate scheduler for Phase 1
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.phase1_epochs)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': []
    }
    
    best_val_f1 = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    patience = config.early_stopping_patience
    
    print("\n" + "="*60)
    print("Starting Phase 1 Training (Head-Only)")
    print(f"Phase 1 epochs: {config.phase1_epochs}")
    print(f"Phase 1 learning rate: {config.phase1_lr}")
    print(f"Batch size: {config.batch_size}")
    print(f"Augmentation: Strong (ResizedCrop, HFlip, Rotation)")
    print(f"Early stopping patience: {patience}")
    print(f"Evaluation metric: Weighted F1-Score")
    print("="*60)
    
    # Training loop - Phase 1
    current_phase = 1
    for epoch in range(1, config.phase1_epochs + 1):
        print(f"\nEpoch {epoch}/{config.phase1_epochs} (Phase 1)")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, config.device, config.use_amp, binary_criterion)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        # Validate
        val_loss, val_preds, val_labels = validate(model, val_loader, criterion, config.device, config.use_amp, binary_criterion=binary_criterion)
        history['val_loss'].append(val_loss)
        
        # Calculate validation metrics
        val_acc = accuracy_score(val_labels, val_preds) * 100
        val_precision = precision_score(val_labels, val_preds, average='weighted', zero_division=0)
        val_recall = recall_score(val_labels, val_preds, average='weighted', zero_division=0)
        val_f1 = f1_score(val_labels, val_preds, average='weighted', zero_division=0)
        
        history['val_acc'].append(val_acc)
        history['val_precision'].append(val_precision)
        history['val_recall'].append(val_recall)
        history['val_f1'].append(val_f1)
        
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val F1: {val_f1:.4f}")
        
        # Learning rate scheduling
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Current learning rate: {current_lr:.2e}")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
            }, config.output_dir / "models" / "best_model.pth")
            print(f"✓ Best model saved! (F1: {val_f1:.4f})")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s)")
            
            if epochs_no_improve >= patience:
                print(f"\n⚠️ Early stopping triggered at epoch {epoch} (no improvement for {patience} epochs)")
                break
    
    # PHASE 2: Partial fine-tuning (unfreeze ONLY last transformer blocks)
    print("\n" + "="*60)
    print("PHASE 2: Partial Fine-tuning")
    print("="*60)
    
    # Determine which blocks to unfreeze (blocks >= this threshold)
    # VIT_New12 used 4 blocks (8-11) → 25.9% overfitting gap
    # Reducing to 2 blocks (10-11) cuts trainable params ~50%
    unfreeze_from_block = 8
    total_blocks = 12  # ViT-Base has 12 transformer blocks (0-11)
    num_unfrozen_blocks = total_blocks - unfreeze_from_block
    
    print(f"Unfreezing last {num_unfrozen_blocks} transformer blocks (blocks {unfreeze_from_block}-{total_blocks-1}) + both classifier heads...")
    
    # Unfreeze only last n transformer blocks + classifier
    for name, param in model.named_parameters():
        if 'classifier' in name:
            param.requires_grad = True
        elif 'encoder.layer' in name:
            # Extract layer number from name like 'vit.encoder.layer.11.attention...'
            layer_num = int(name.split('encoder.layer.')[1].split('.')[0])
            if layer_num >= unfreeze_from_block:
                param.requires_grad = True
            else:
                param.requires_grad = False
        else:
            param.requires_grad = False
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    # New optimizer with differential learning rates for Phase 2
    # Lower LR for transformer blocks, higher LR for classifier
    param_groups = [
        {'params': [p for n, p in model.named_parameters() if p.requires_grad and 'classifier' not in n], 
         'lr': config.phase2_lr * 0.5},  # Lower LR for transformer layers
        {'params': [p for n, p in model.named_parameters() if p.requires_grad and 'classifier' in n], 
         'lr': config.phase2_lr}  # Higher LR for classifier
    ]
    optimizer = optim.AdamW(param_groups, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.phase2_epochs)
    
    print(f"\nPhase 2 learning rate: {config.phase2_lr}")
    print(f"Phase 2 epochs: {config.phase2_epochs}")
    
    current_phase = 2
    
    # Reset early stopping counter for Phase 2
    epochs_no_improve = 0
    
    # Training loop - Phase 2
    for epoch in range(1, config.phase2_epochs + 1):
        print(f"\nEpoch {epoch}/{config.phase2_epochs} (Phase 2)")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, config.device, config.use_amp, binary_criterion)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        # Validate
        val_loss, val_preds, val_labels = validate(model, val_loader, criterion, config.device, config.use_amp, binary_criterion=binary_criterion)
        history['val_loss'].append(val_loss)
        
        # Calculate validation metrics
        val_acc = accuracy_score(val_labels, val_preds) * 100
        val_precision = precision_score(val_labels, val_preds, average='weighted', zero_division=0)
        val_recall = recall_score(val_labels, val_preds, average='weighted', zero_division=0)
        val_f1 = f1_score(val_labels, val_preds, average='weighted', zero_division=0)
        
        history['val_acc'].append(val_acc)
        history['val_precision'].append(val_precision)
        history['val_recall'].append(val_recall)
        history['val_f1'].append(val_f1)
        
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val F1: {val_f1:.4f}")
        
        # Learning rate scheduling
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Current learning rate: {current_lr:.2e}")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = config.phase1_epochs + epoch
            epochs_no_improve = 0
            torch.save({
                'epoch': config.phase1_epochs + epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
            }, config.output_dir / "models" / "best_model.pth")
            print(f"✓ Best model saved! (F1: {val_f1:.4f})")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s)")
            
            if epochs_no_improve >= patience:
                print(f"\n⚠️ Early stopping triggered at epoch {epoch} (no improvement for {patience} epochs)")
                break
    
    print("\n" + "="*60)
    print(f"Training completed! Best Val F1: {best_val_f1:.4f} at Epoch {best_epoch}")
    print(f"Training method: Two-Phase Partial Fine-tuning")
    print(f"Phase 1: Head-only ({config.phase1_epochs} epochs)")
    print(f"Phase 2: Last 4 blocks + head ({config.phase2_epochs} epochs)")
    print("="*60)
    
    # Plot training history
    plot_training_history(history)
    
    # Load best model for final evaluation
    print("\nLoading best model for final evaluation...")
    checkpoint = torch.load(config.output_dir / "models" / "best_model.pth")
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from epoch {checkpoint['epoch']} with Val F1: {checkpoint['val_f1']:.4f}")
    
    # Final evaluation on all splits
    print("\n" + "="*60)
    print("Final Evaluation")
    print("="*60)
    
    # Train set evaluation
    print("\nEvaluating on training set...")
    _, train_preds, train_labels, train_probs = validate(model, train_loader, criterion, config.device, config.use_amp, return_probs=True, binary_criterion=binary_criterion)
    train_report = generate_report(train_labels, train_preds, "Train", y_probs=train_probs)
    save_report_to_file(train_report, "Train")
    plot_confusion_matrix(np.array(train_report['confusion_matrix']), "Train")
    plot_roc_curves(train_labels, train_probs, "Train")
    
    # Validation set evaluation
    print("\nEvaluating on validation set...")
    _, val_preds, val_labels, val_probs = validate(model, val_loader, criterion, config.device, config.use_amp, return_probs=True, binary_criterion=binary_criterion)
    val_report = generate_report(val_labels, val_preds, "Validation", y_probs=val_probs)
    save_report_to_file(val_report, "Validation")
    plot_confusion_matrix(np.array(val_report['confusion_matrix']), "Validation")
    plot_roc_curves(val_labels, val_probs, "Validation")
    
    # Save training history
    history_path = config.output_dir / "reports" / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"\nSaved training history: {history_path.name}")
    
    # Create summary report
    summary_path = config.output_dir / "reports" / "summary_report.txt"
    with open(summary_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("ViT Two-Phase Partial Fine-tuning with Hierarchical Inference\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model: {config.model_name}\n")
        f.write(f"Training method: Two-Phase Partial Fine-tuning\n")
        f.write(f"Inference method: Hierarchical (binary head -> subtype)\n")
        f.write(f"Phase 1: Head-only training ({config.phase1_epochs} epochs, LR={config.phase1_lr})\n")
        f.write(f"Phase 2: Last {num_unfrozen_blocks} blocks (blocks {unfreeze_from_block}-{total_blocks-1}) + heads ({config.phase2_epochs} epochs planned, {len(history['train_loss'])-config.phase1_epochs} actual, LR={config.phase2_lr})\n")
        f.write(f"Loss: FocalLoss + Binary auxiliary + Confusion penalty (0.6/0.35/0.05)\n")
        f.write(f"Data: Original Images (imbalanced classes)\n")
        f.write(f"Training completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total epochs trained: {len(history['train_loss'])}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Best validation F1: {best_val_f1:.4f}\n\n")
        
        f.write("Dataset Information:\n")
        f.write(f"  Classes: {', '.join(config.class_names)}\n")
        f.write(f"  Train samples: {len(train_data[0])}\n")
        f.write(f"  Validation samples: {len(val_data[0])}\n\n")
        
        f.write("Final Performance:\n")
        f.write(f"  Train - Acc: {train_report['accuracy']:.4f}, F1: {train_report['f1_weighted']:.4f}\n")
        f.write(f"  Val   - Acc: {val_report['accuracy']:.4f}, F1: {val_report['f1_weighted']:.4f}\n")
    
    print(f"\nSaved summary report: {summary_path.name}")
    
    print("\n" + "="*60)
    print("All reports and plots saved successfully!")
    print(f"Output directory: {config.output_dir}")
    print("="*60)

if __name__ == "__main__":
    # Required for Windows multiprocessing with DataLoader workers
    import multiprocessing
    multiprocessing.freeze_support()
    main()
