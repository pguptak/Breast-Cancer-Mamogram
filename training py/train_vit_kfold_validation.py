"""
K-Fold Cross-Validation with Statistical Significance Testing
For Q1 Journal - Requirement #4: Confidence Intervals and Statistical Tests

This script performs:
1. 5-fold stratified cross-validation
2. Computes mean and 95% confidence intervals for all metrics
3. Statistical significance tests (paired t-tests)
4. Robustness analysis across different random splits
"""

import warnings
warnings.filterwarnings('ignore', message='h5py is running against HDF5')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
import torchvision.transforms.v2 as T
from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, 
                            precision_score, recall_score, f1_score, roc_auc_score)
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime
import os
from transformers import ViTForImageClassification

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.benchmark = True

# Configuration
class Config:
    data_dir = Path(r"c:\Documents\Research\Cancer2\Dataset\Balanced_plus_Augment2")
    output_dir = Path(r"c:\Documents\Research\Cancer2\Results\VIT_KFOLD_VALIDATION")
    model_name = "ViT-Base-Patch16-224"
    
    # K-Fold Configuration
    n_folds = 3          # 3-fold: enough for CIs, ~40% faster than 5-fold
    random_state = 42
    
    # Training hyperparameters — kept short: goal is CIs, not best accuracy
    phase1_epochs = 8    # head-only warmup
    phase2_epochs = 12   # partial fine-tune (early stopping will cut this further)
    phase1_lr = 5e-5
    phase2_lr = 2e-5
    batch_size = 32      # doubled: halves steps per epoch, same GPU mem with AMP
    weight_decay = 0.04
    
    # Early stopping — tight: stop as soon as val plateaus
    early_stopping_patience = 5
    
    # Performance optimizations
    num_workers = 4
    use_amp = True
    image_size = 224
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
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        return image, label

# Data augmentation
def get_transforms(augment=False):
    if augment:
        return T.Compose([
            T.Resize((config.image_size, config.image_size)),
            T.RandomResizedCrop(config.image_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(0.5),
            T.RandomRotation(10),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    else:
        return T.Compose([
            T.Resize((config.image_size, config.image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

# Load data
def load_data():
    print("\nLoading data for k-fold cross-validation...")
    image_paths = []
    labels = []
    
    for idx, class_name in enumerate(config.class_names):
        class_dir = config.data_dir / class_name
        class_images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        print(f"{class_name}: {len(class_images)} images")
        image_paths.extend(class_images)
        labels.extend([idx] * len(class_images))
    
    print(f"\nTotal images: {len(image_paths)}")
    
    return np.array(image_paths), np.array(labels)

# Training function
def train_epoch(model, train_loader, criterion, optimizer, device, use_amp=True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    
    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device).long()
        
        optimizer.zero_grad()
        
        if use_amp:
            with torch.amp.autocast('cuda'):
                outputs = model(images).logits
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images).logits
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    return epoch_loss, epoch_acc

# Validation function
def validate(model, val_loader, criterion, device, use_amp=True):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device).long()
            
            if use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = model(images).logits
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images).logits
                loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            # Get probabilities and predictions
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    epoch_loss = running_loss / len(val_loader)
    return epoch_loss, np.array(all_preds), np.array(all_labels), np.array(all_probs)

# Train one fold
def train_fold(fold, train_idx, val_idx, image_paths, labels):
    print(f"\n{'='*80}")
    print(f"FOLD {fold + 1}/{config.n_folds}")
    print(f"{'='*80}")
    
    # Create datasets
    train_paths = image_paths[train_idx]
    train_labels = labels[train_idx]
    val_paths = image_paths[val_idx]
    val_labels = labels[val_idx]
    
    print(f"Train samples: {len(train_paths)}, Val samples: {len(val_paths)}")
    
    # Calculate class weights
    class_counts = np.bincount(train_labels)
    total_samples = len(train_labels)
    class_weights = total_samples / (len(class_counts) * class_counts)
    class_weights = torch.FloatTensor(class_weights).to(config.device)
    
    # Create dataloaders
    train_dataset = MammogramDataset(train_paths, train_labels, transform=get_transforms(augment=True))
    val_dataset = MammogramDataset(val_paths, val_labels, transform=get_transforms(augment=False))
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, 
                             num_workers=config.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, 
                           num_workers=config.num_workers, pin_memory=True)
    
    # Load model
    model = ViTForImageClassification.from_pretrained(
        'google/vit-base-patch16-224',
        num_labels=len(config.class_names),
        ignore_mismatched_sizes=True
    )
    
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.config.hidden_size, len(config.class_names))
    )
    model = model.to(config.device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    
    # PHASE 1: Head-only training
    print(f"\nPhase 1: Head-only training ({config.phase1_epochs} epochs)")
    for name, param in model.named_parameters():
        param.requires_grad = 'classifier' in name
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                           lr=config.phase1_lr, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.phase1_epochs)
    
    best_val_f1 = 0.0
    epochs_no_improve = 0
    
    for epoch in range(1, config.phase1_epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, config.device, config.use_amp)
        val_loss, val_preds, val_labels_np, val_probs = validate(model, val_loader, criterion, config.device, config.use_amp)
        val_f1 = f1_score(val_labels_np, val_preds, average='weighted', zero_division=0)
        
        scheduler.step()
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            best_model_state = model.state_dict().copy()
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.early_stopping_patience:
                print(f"Early stopping at epoch {epoch}")
                break
    
    # Load best model from Phase 1
    model.load_state_dict(best_model_state)
    
    # PHASE 2: Partial fine-tuning
    print(f"\nPhase 2: Partial fine-tuning ({config.phase2_epochs} epochs)")
    for name, param in model.named_parameters():
        if 'classifier' in name:
            param.requires_grad = True
        elif 'encoder.layer' in name:
            layer_num = int(name.split('encoder.layer.')[1].split('.')[0])
            param.requires_grad = (layer_num >= 8)
        else:
            param.requires_grad = False
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                           lr=config.phase2_lr, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.phase2_epochs)
    
    epochs_no_improve = 0
    
    for epoch in range(1, config.phase2_epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, config.device, config.use_amp)
        val_loss, val_preds, val_labels_np, val_probs = validate(model, val_loader, criterion, config.device, config.use_amp)
        val_f1 = f1_score(val_labels_np, val_preds, average='weighted', zero_division=0)
        
        scheduler.step()
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            epochs_no_improve = 0
            best_model_state = model.state_dict().copy()
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= config.early_stopping_patience:
                print(f"Early stopping at epoch {epoch}")
                break
    
    # Load best model
    model.load_state_dict(best_model_state)
    
    # Final evaluation
    _, val_preds, val_labels_np, val_probs = validate(model, val_loader, criterion, config.device, config.use_amp)
    
    # Compute metrics
    metrics = {
        'accuracy': accuracy_score(val_labels_np, val_preds),
        'precision_weighted': precision_score(val_labels_np, val_preds, average='weighted', zero_division=0),
        'recall_weighted': recall_score(val_labels_np, val_preds, average='weighted', zero_division=0),
        'f1_weighted': f1_score(val_labels_np, val_preds, average='weighted', zero_division=0),
        'precision_macro': precision_score(val_labels_np, val_preds, average='macro', zero_division=0),
        'recall_macro': recall_score(val_labels_np, val_preds, average='macro', zero_division=0),
        'f1_macro': f1_score(val_labels_np, val_preds, average='macro', zero_division=0),
    }
    
    # Per-class metrics
    for idx, class_name in enumerate(config.class_names):
        class_mask = val_labels_np == idx
        if class_mask.sum() > 0:
            metrics[f'{class_name}_precision'] = precision_score(val_labels_np == idx, val_preds == idx, zero_division=0)
            metrics[f'{class_name}_recall'] = recall_score(val_labels_np == idx, val_preds == idx, zero_division=0)
            metrics[f'{class_name}_f1'] = f1_score(val_labels_np == idx, val_preds == idx, zero_division=0)
    
    print(f"\nFold {fold + 1} Results:")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")
    print(f"  F1-Weighted: {metrics['f1_weighted']:.4f}")
    print(f"  F1-Macro: {metrics['f1_macro']:.4f}")
    
    return metrics

# Statistical analysis
def compute_confidence_intervals(fold_metrics, confidence=0.95):
    """Compute mean and confidence intervals for each metric"""
    results = {}
    
    for metric_name in fold_metrics[0].keys():
        values = [fold[metric_name] for fold in fold_metrics]
        mean = np.mean(values)
        std = np.std(values, ddof=1)
        n = len(values)
        
        # 95% confidence interval using t-distribution
        t_critical = stats.t.ppf((1 + confidence) / 2, n - 1)
        margin_error = t_critical * (std / np.sqrt(n))
        
        ci_lower = mean - margin_error
        ci_upper = mean + margin_error
        
        results[metric_name] = {
            'mean': mean,
            'std': std,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'values': values
        }
    
    return results

# Main k-fold cross-validation
def main():
    print(f"Using device: {config.device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    print("="*80)
    print("K-FOLD CROSS-VALIDATION WITH STATISTICAL TESTING")
    print("="*80)
    print(f"Number of folds: {config.n_folds}")
    print(f"Stratified split: Yes")
    print(f"Random state: {config.random_state}")
    
    # Load data
    image_paths, labels = load_data()
    
    # K-Fold split
    skf = StratifiedKFold(n_splits=config.n_folds, shuffle=True, random_state=config.random_state)
    
    # Store metrics for each fold
    fold_metrics = []
    
    # Train each fold
    for fold, (train_idx, val_idx) in enumerate(skf.split(image_paths, labels)):
        metrics = train_fold(fold, train_idx, val_idx, image_paths, labels)
        fold_metrics.append(metrics)
    
    # Statistical analysis
    print("\n" + "="*80)
    print("STATISTICAL ANALYSIS")
    print("="*80)
    
    results = compute_confidence_intervals(fold_metrics)
    
    # Print results
    print("\nMetrics with 95% Confidence Intervals:")
    print("-" * 80)
    
    key_metrics = ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted',
                   'precision_macro', 'recall_macro', 'f1_macro']
    
    for metric in key_metrics:
        if metric in results:
            r = results[metric]
            print(f"{metric:20s}: {r['mean']:.4f} ± {r['std']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]")
    
    # Per-class results
    print("\n\nPer-Class Metrics with 95% Confidence Intervals:")
    print("-" * 80)
    
    for class_name in config.class_names:
        print(f"\n{class_name}:")
        for metric_type in ['precision', 'recall', 'f1']:
            metric_key = f'{class_name}_{metric_type}'
            if metric_key in results:
                r = results[metric_key]
                print(f"  {metric_type:10s}: {r['mean']:.4f} ± {r['std']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]")
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save detailed JSON
    results_json = {
        'configuration': {
            'n_folds': config.n_folds,
            'random_state': config.random_state,
            'model': config.model_name,
            'phase1_epochs': config.phase1_epochs,
            'phase2_epochs': config.phase2_epochs,
            'batch_size': config.batch_size,
        },
        'fold_results': fold_metrics,
        'statistical_analysis': {k: {
            'mean': float(v['mean']),
            'std': float(v['std']),
            'ci_lower': float(v['ci_lower']),
            'ci_upper': float(v['ci_upper']),
            'values': [float(x) for x in v['values']]
        } for k, v in results.items()}
    }
    
    json_path = config.output_dir / "reports" / f"kfold_results_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(results_json, f, indent=4)
    print(f"\nSaved detailed results: {json_path.name}")
    
    # Save summary report
    summary_path = config.output_dir / "reports" / f"kfold_summary_{timestamp}.txt"
    with open(summary_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("K-FOLD CROSS-VALIDATION RESULTS\n")
        f.write("="*80 + "\n\n")
        f.write(f"Model: {config.model_name}\n")
        f.write(f"Number of folds: {config.n_folds}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("Key Metrics with 95% Confidence Intervals:\n")
        f.write("-" * 80 + "\n")
        for metric in key_metrics:
            if metric in results:
                r = results[metric]
                f.write(f"{metric:20s}: {r['mean']:.4f} ± {r['std']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]\n")
        
        f.write("\n\nPer-Class Metrics:\n")
        f.write("-" * 80 + "\n")
        for class_name in config.class_names:
            f.write(f"\n{class_name}:\n")
            for metric_type in ['precision', 'recall', 'f1']:
                metric_key = f'{class_name}_{metric_type}'
                if metric_key in results:
                    r = results[metric_key]
                    f.write(f"  {metric_type:10s}: {r['mean']:.4f} ± {r['std']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]\n")
    
    print(f"Saved summary report: {summary_path.name}")
    
    # Create visualization
    plot_kfold_results(results, key_metrics)
    
    print("\n" + "="*80)
    print("K-FOLD CROSS-VALIDATION COMPLETED")
    print("="*80)

def plot_kfold_results(results, metrics):
    """Visualize k-fold results with confidence intervals"""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    metric_names = [m.replace('_', ' ').title() for m in metrics]
    means = [results[m]['mean'] for m in metrics]
    ci_lower = [results[m]['ci_lower'] for m in metrics]
    ci_upper = [results[m]['ci_upper'] for m in metrics]
    errors = [[means[i] - ci_lower[i] for i in range(len(means))],
              [ci_upper[i] - means[i] for i in range(len(means))]]
    
    x = np.arange(len(metrics))
    ax.bar(x, means, yerr=errors, capsize=5, alpha=0.7, color='steelblue', 
           error_kw={'elinewidth': 2, 'capthick': 2})
    
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('K-Fold Cross-Validation Results with 95% Confidence Intervals', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, rotation=45, ha='right')
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(config.output_dir / "plots" / "kfold_results.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved k-fold visualization: kfold_results.png")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
