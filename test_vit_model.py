import warnings
warnings.filterwarnings('ignore', message='h5py is running against HDF5')

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision.transforms.v2 as T
from pathlib import Path
from PIL import Image
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime
import os
from transformers import ViTForImageClassification

# ============================================================
# CONFIGURATION - EDIT THESE PATHS
# ============================================================
class Config:
    # Path to your trained model checkpoint
    model_path = Path(r"c:\Documents\Research\Cancer2\VIT_PRIOR\MAIN\models_001\best_model.pth")
    
    # Path to your test dataset folder (should contain class subfolders)
    test_data_dir = Path(r"c:\Documents\Research\Cancer2\Dataset\Test_IMAGES")
    
    # Output directory for test results
    output_dir = Path(r"c:\Documents\Research\Cancer2\TEST_RESULTS_VIT_BALANCED_PARTIAL_SENT_TO_SIR_NO_AUG")
    
    # Model configuration
    model_name = "ViT-Base-Patch16-224"
    image_size = 224
    batch_size = 16
    num_classes = 4
    class_names = ['Benign_calcified', 'Benign_mass', 'Malignant_calcified', 'Malignant_mass']
    
    # Test-time augmentation (TTA) - set to False for standard testing
    use_tta = False  # Changed to False - standard testing without augmentation
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

config = Config()

# Create output directories
(config.output_dir / "plots").mkdir(parents=True, exist_ok=True)
(config.output_dir / "reports").mkdir(parents=True, exist_ok=True)

# ============================================================
# Dataset Class
# ============================================================
class MammogramDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ============================================================
# Data Loading
# ============================================================
def load_test_data():
    """Load test data from class folders"""
    print("\nLoading test data...")
    
    image_paths = []
    labels = []
    class_distribution = {}
    
    for class_idx, class_name in enumerate(config.class_names):
        class_dir = config.test_data_dir / class_name
        
        if not class_dir.exists():
            print(f"Warning: {class_name} folder not found!")
            continue
        
        class_images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
        
        for img_path in class_images:
            image_paths.append(img_path)
            labels.append(class_idx)
        
        class_distribution[class_name] = len(class_images)
        print(f"{class_name}: {len(class_images)} images")
    
    print(f"\nTotal test images: {len(image_paths)}")
    
    # Print class distribution
    print("\nTest distribution:")
    for class_name, count in class_distribution.items():
        percentage = (count / len(image_paths)) * 100
        print(f"  {class_name}: {count} ({percentage:.1f}%)")
    
    return image_paths, labels

# ============================================================
# Data Transforms
# ============================================================
def get_test_transforms(augment=False):
    """Test transforms - with optional augmentation for TTA"""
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

# ============================================================
# Model Loading
# ============================================================
def load_model():
    """Load trained ViT model from checkpoint"""
    print(f"\nLoading model from: {config.model_path}")
    
    # Initialize model
    model = ViTForImageClassification.from_pretrained(
        "google/vit-base-patch16-224",
        num_labels=config.num_classes,
        ignore_mismatched_sizes=True
    )
    
    # Load checkpoint
    if not config.model_path.exists():
        raise FileNotFoundError(f"Model not found at: {config.model_path}")
    
    checkpoint = torch.load(config.model_path, map_location=config.device)
    
    # Extract model state dict (handle different checkpoint formats)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
        print("Loaded model state dict")
    
    model.to(config.device)
    model.eval()
    
    print(f"Model loaded successfully on {config.device}")
    return model

# ============================================================
# Testing Function
# ============================================================
def test_model(model, test_loader):
    """Evaluate model on test set"""
    print("\n" + "="*60)
    print("Testing Model on Test Set")
    print("="*60)
    
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(test_loader, desc="Testing")
        for images, labels in pbar:
            images = images.to(config.device)
            labels = labels.to(config.device).long()
            
            # Forward pass
            outputs = model(images).logits
            probs = torch.nn.functional.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    return np.array(all_labels), np.array(all_preds), np.array(all_probs)

# ============================================================
# Metrics Calculation
# ============================================================
def calculate_metrics(y_true, y_pred, y_probs):
    """Calculate comprehensive metrics"""
    print("\n" + "="*60)
    print("Test Results")
    print("="*60)
    
    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    print(f"\nOverall Metrics:")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"\nWeighted Metrics:")
    print(f"  Precision: {precision_weighted:.4f}")
    print(f"  Recall: {recall_weighted:.4f}")
    print(f"  F1-Score: {f1_weighted:.4f}")
    print(f"\nMacro Metrics (class-balanced):")
    print(f"  Precision: {precision_macro:.4f}")
    print(f"  Recall: {recall_macro:.4f}")
    print(f"  F1-Score: {f1_macro:.4f}")
    
    # Per-class metrics
    print(f"\nPer-Class Metrics:")
    class_report = classification_report(
        y_true, y_pred,
        target_names=config.class_names,
        output_dict=True,
        zero_division=0
    )
    
    for class_name in config.class_names:
        if class_name in class_report:
            metrics = class_report[class_name]
            print(f"\n  {class_name}:")
            print(f"    Precision: {metrics['precision']:.4f}")
            print(f"    Recall: {metrics['recall']:.4f}")
            print(f"    F1-Score: {metrics['f1-score']:.4f}")
            print(f"    Support: {int(metrics['support'])}")
    
    # Confusion matrix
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
        'confusion_matrix': cm.tolist(),
        'classification_report': class_report
    }

# ============================================================
# Visualization Functions
# ============================================================
def plot_confusion_matrix(cm, filename_prefix="test"):
    """Plot confusion matrix in two formats"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Raw counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=config.class_names, 
                yticklabels=config.class_names,
                ax=axes[0], cbar_kws={'label': 'Count'})
    axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('True Label', fontsize=12)
    axes[0].set_xlabel('Predicted Label', fontsize=12)
    
    # Plot 2: Normalized (percentages)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues',
                xticklabels=config.class_names,
                yticklabels=config.class_names,
                ax=axes[1], cbar_kws={'label': 'Percentage'})
    axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('True Label', fontsize=12)
    axes[1].set_xlabel('Predicted Label', fontsize=12)
    
    plt.tight_layout()
    
    save_path = config.output_dir / "plots" / f"{filename_prefix}_confusion_matrix.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nSaved confusion matrix: {save_path.name}")

def plot_per_class_metrics(metrics_dict):
    """Plot per-class precision, recall, and F1 scores"""
    classes = config.class_names
    class_report = metrics_dict['classification_report']
    
    precision_scores = [class_report[cls]['precision'] for cls in classes]
    recall_scores = [class_report[cls]['recall'] for cls in classes]
    f1_scores = [class_report[cls]['f1-score'] for cls in classes]
    
    x = np.arange(len(classes))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, precision_scores, width, label='Precision', color='skyblue')
    ax.bar(x, recall_scores, width, label='Recall', color='lightgreen')
    ax.bar(x + width, f1_scores, width, label='F1-Score', color='salmon')
    
    ax.set_xlabel('Class', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Per-Class Performance Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    ax.set_ylim(0, 1.0)
    
    plt.tight_layout()
    save_path = config.output_dir / "plots" / "per_class_metrics.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved per-class metrics: {save_path.name}")

# ============================================================
# Report Saving
# ============================================================
def save_test_report(metrics_dict, y_true, y_pred):
    """Save comprehensive test report"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # JSON report
    json_path = config.output_dir / "reports" / f"test_report_{timestamp}.json"
    report_data = {
        'model_path': str(config.model_path),
        'test_data_dir': str(config.test_data_dir),
        'timestamp': timestamp,
        'num_test_samples': len(y_true),
        'metrics': metrics_dict
    }
    
    with open(json_path, 'w') as f:
        json.dump(report_data, f, indent=4)
    print(f"\nSaved JSON report: {json_path.name}")
    
    # Text report
    txt_path = config.output_dir / "reports" / f"test_report_{timestamp}.txt"
    with open(txt_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("ViT Model - Test Set Evaluation Report\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model: {config.model_name}\n")
        f.write(f"Model Path: {config.model_path}\n")
        f.write(f"Test Data: {config.test_data_dir}\n")
        f.write(f"Test Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Test Samples: {len(y_true)}\n\n")
        
        f.write("="*60 + "\n")
        f.write("Overall Metrics\n")
        f.write("="*60 + "\n")
        f.write(f"Accuracy: {metrics_dict['accuracy']:.4f} ({metrics_dict['accuracy']*100:.2f}%)\n\n")
        
        f.write("Weighted Metrics:\n")
        f.write(f"  Precision: {metrics_dict['precision_weighted']:.4f}\n")
        f.write(f"  Recall: {metrics_dict['recall_weighted']:.4f}\n")
        f.write(f"  F1-Score: {metrics_dict['f1_weighted']:.4f}\n\n")
        
        f.write("Macro Metrics (class-balanced):\n")
        f.write(f"  Precision: {metrics_dict['precision_macro']:.4f}\n")
        f.write(f"  Recall: {metrics_dict['recall_macro']:.4f}\n")
        f.write(f"  F1-Score: {metrics_dict['f1_macro']:.4f}\n\n")
        
        f.write("="*60 + "\n")
        f.write("Per-Class Metrics\n")
        f.write("="*60 + "\n")
        
        class_report = metrics_dict['classification_report']
        for class_name in config.class_names:
            if class_name in class_report:
                cls_data = class_report[class_name]
                f.write(f"\n{class_name}:\n")
                f.write(f"  Precision: {cls_data['precision']:.4f}\n")
                f.write(f"  Recall: {cls_data['recall']:.4f}\n")
                f.write(f"  F1-Score: {cls_data['f1-score']:.4f}\n")
                f.write(f"  Support: {int(cls_data['support'])}\n")
        
        f.write("\n" + "="*60 + "\n")
        f.write("Confusion Matrix\n")
        f.write("="*60 + "\n")
        cm = np.array(metrics_dict['confusion_matrix'])
        f.write(str(cm) + "\n")
    
    print(f"Saved text report: {txt_path.name}")
    
    # CSV report
    csv_path = config.output_dir / "reports" / f"test_metrics_{timestamp}.csv"
    metrics_data = []
    for class_name in config.class_names:
        if class_name in class_report:
            cls_data = class_report[class_name]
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

# ============================================================
# Main Function
# ============================================================
def main():
    print("="*60)
    print("ViT Model Testing Script")
    print("="*60)
    print(f"\nUsing device: {config.device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    # Load test data
    image_paths, labels = load_test_data()
    
    if len(image_paths) == 0:
        print("\nError: No test images found!")
        return
    
    # Create test dataset and loader
    if config.use_tta:
        print("\n⚠️ Test-Time Augmentation (TTA) ENABLED - applying augmentation during testing")
        print("   Augmentations: RandomResizedCrop, RandomHorizontalFlip, RandomRotation")
    else:
        print("\n✓ Standard testing - no augmentation")
    
    test_transform = get_test_transforms(augment=config.use_tta)
    test_dataset = MammogramDataset(image_paths, labels, transform=test_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if config.device.type == 'cuda' else False
    )
    
    print(f"\nTest loader created: {len(test_loader)} batches")
    
    # Load model
    model = load_model()
    
    # Test model
    y_true, y_pred, y_probs = test_model(model, test_loader)
    
    # Calculate metrics
    metrics_dict = calculate_metrics(y_true, y_pred, y_probs)
    
    # Generate visualizations
    print("\n" + "="*60)
    print("Generating Visualizations")
    print("="*60)
    plot_confusion_matrix(np.array(metrics_dict['confusion_matrix']))
    plot_per_class_metrics(metrics_dict)
    
    # Save reports
    print("\n" + "="*60)
    print("Saving Reports")
    print("="*60)
    save_test_report(metrics_dict, y_true, y_pred)
    
    print("\n" + "="*60)
    print("Testing Complete!")
    print("="*60)
    print(f"\nAll results saved to: {config.output_dir}")
    print(f"  - Plots: {config.output_dir / 'plots'}")
    print(f"  - Reports: {config.output_dir / 'reports'}")

if __name__ == "__main__":
    main()
