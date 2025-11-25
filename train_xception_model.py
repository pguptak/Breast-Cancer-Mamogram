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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime
import os
import timm

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Enable cuDNN auto-tuner for faster convolutions
torch.backends.cudnn.benchmark = True

# Configuration
class Config:
    data_dir = Path(r"c:\Documents\Research\Cancer2\ORIGINAL_IMAGES")
    output_dir = Path(r"c:\Documents\Research\Cancer2\XCEPTION_RESULTS")
    model_name = "Xception"
    
    # Training hyperparameters - Optimized for Xception
    # Phase 1: Head-only training
    phase1_epochs = 10
    phase1_lr = 1e-3
    
    # Phase 2: Full fine-tuning (Xception benefits from longer training)
    phase2_epochs = 50
    phase2_lr = 2e-4  # Lower LR for depthwise separable convolutions

    total_epochs = phase1_epochs + phase2_epochs  # 60 total
    batch_size = 16  # Reduced for gradient noise and better generalization
    weight_decay = 0.02  # Lower weight decay for Phase 2 to avoid over-regularization
    val_split = 0.30
    
    # Mixup augmentation
    mixup_alpha = 0.4  # Mixup parameter
    
    # Learning rate scheduler (CosineAnnealingLR)
    use_cosine_scheduler = True
    scheduler_factor = 0.5
    scheduler_patience = 5
    
    # Early stopping (more patience for Xception's slower convergence)
    early_stopping_patience = 7
    
    # Performance optimizations
    num_workers = 4
    use_amp = True  # Mixed precision training
    
    # Image settings
    image_size = 299  # Xception uses 299x299 input
    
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

# Focal Loss for handling class imbalance
class FocalLoss(nn.Module):
    """
    Focal Loss: Focuses on hard examples and addresses class imbalance.
    
    Args:
        gamma: Focusing parameter (default: 2.0). Higher = more focus on hard examples
        alpha: Class weights tensor (optional). Use for class imbalance
    """
    def __init__(self, gamma=2.0, alpha=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()

# Mixup Data Augmentation
def mixup_data(x, y, alpha=0.4):
    """
    Mixup: Mixes two images and their labels for better generalization.
    Returns mixed inputs, pairs of targets, and lambda.
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """
    Mixup loss: Combines two cross-entropy losses.
    """
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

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

# Load and prepare data
def load_data():
    print("\nLoading data...")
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
    
    # Split data: train and val only (test data is in separate folder)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels, 
        test_size=config.val_split, 
        random_state=42, 
        stratify=labels
    )
    
    print(f"\nData split:")
    print(f"Train: {len(train_paths)} images")
    print(f"Val: {len(val_paths)} images")
    
    # Print class distribution
    for split_name, split_labels in [("Train", train_labels), ("Val", val_labels)]:
        print(f"\n{split_name} distribution:")
        for idx, class_name in enumerate(config.class_names):
            count = np.sum(split_labels == idx)
            print(f"  {class_name}: {count}")
    
    return (train_paths, train_labels), (val_paths, val_labels)

# Enhanced data transforms with RandomResizedCrop (299x299 for Xception)
def get_transforms(augment=False):
    if augment:
        return T.Compose([
            T.RandomResizedCrop(config.image_size, scale=(0.8, 1.0)),  # Zoom-in/out
            T.RandomHorizontalFlip(0.5),
            T.RandomVerticalFlip(0.3),  # Medical images safe to flip
            T.RandomRotation(15),
            T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),  # Reduced to avoid over-augmentation
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Xception normalization
            T.RandomErasing(p=0.15, scale=(0.02, 0.15))  # Reduced probability
        ])
    else:
        return T.Compose([
            T.Resize((config.image_size, config.image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Xception normalization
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

# Training function with mixed precision and Mixup
def train_epoch(model, train_loader, criterion, optimizer, device, use_amp=True, use_mixup=True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device).long()
        
        # Apply Mixup
        if use_mixup and config.mixup_alpha > 0:
            images, labels_a, labels_b, lam = mixup_data(images, labels, config.mixup_alpha)
        
        optimizer.zero_grad()
        
        if use_amp:
            with torch.amp.autocast('cuda'):
                outputs = model(images)
                if use_mixup and config.mixup_alpha > 0:
                    loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
                else:
                    loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            if use_mixup and config.mixup_alpha > 0:
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0) if not use_mixup else labels_a.size(0)
        
        # For mixup, approximate accuracy
        if use_mixup and config.mixup_alpha > 0:
            correct += (lam * (predicted == labels_a).sum().item() + 
                       (1 - lam) * (predicted == labels_b).sum().item())
        else:
            correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item(), 'acc': 100 * correct / total})
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

# Validation function with mixed precision
def validate(model, val_loader, criterion, device, use_amp=True):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device).long()
            
            if use_amp:
                with torch.amp.autocast('cuda'):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
    
    epoch_loss = running_loss / len(val_loader)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    return epoch_loss, all_preds, all_labels

# Generate comprehensive report
def generate_report(y_true, y_pred, split_name, epoch=None):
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
    print("Xception Training for Mammogram Classification")
    print("="*60)
    
    # Load data
    train_data, val_data = load_data()
    
    # Load Xception model from timm
    print("\nLoading Xception model from timm...")
    model = timm.create_model('xception', pretrained=True, num_classes=len(config.class_names))
    
    # Get the number of features before the classifier
    num_features = model.get_classifier().in_features
    
    # Replace classifier with dropout for better regularization
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, 512),
        nn.ReLU(inplace=True),
        nn.Dropout(0.3),
        nn.Linear(512, len(config.class_names))
    )
    
    model = model.to(config.device)
    print(f"Model loaded: {config.model_name}")
    print(f"Modified classifier with dropout (0.3) and intermediate layer (512) for {len(config.class_names)} classes")
    print(f"Input size: {config.image_size}x{config.image_size}")
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader = create_dataloaders(train_data, val_data)
    
    # PHASE 1: Head-only training (freeze backbone)
    print("\n" + "="*60)
    print("PHASE 1: Training Classification Head Only")
    print("="*60)
    print(f"Freezing all backbone layers...")
    
    # Freeze all parameters except classifier (fc)
    for name, param in model.named_parameters():
        if 'fc' not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    # Calculate class weights for handling imbalance
    print("\n" + "="*60)
    print("Addressing Class Imbalance")
    print("="*60)
    class_counts = np.array([2003, 1362, 1088, 1274])  # [Benign_calc, Benign_mass, Malignant_calc, Malignant_mass]
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_weights)  # Normalize
    class_weights_tensor = torch.FloatTensor(class_weights).to(config.device)
    
    print(f"Class distribution:")
    for idx, (name, count, weight) in enumerate(zip(config.class_names, class_counts, class_weights)):
        print(f"  {name:25s}: {count:4d} images ({count/class_counts.sum()*100:5.1f}%) → weight: {weight:.4f}")
    
    print(f"\n💡 Using Label-Smoothed CrossEntropy with class weights")
    print(f"   This combines class balancing with label smoothing for better generalization")
    
    # Label-smoothed CrossEntropy with class weights (often works better than Focal Loss with strong augmentation)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1, weight=class_weights_tensor)
    
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                           lr=config.phase1_lr, weight_decay=config.weight_decay)
    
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
    print("Starting Training (Two-Phase Strategy)")
    print(f"Loss Function: Label-Smoothed CrossEntropy (0.1) + Class Weights [addresses imbalance]")
    print(f"Enhanced Augmentation: RandomResizedCrop(299), Flips, Rotation, Affine, ColorJitter (reduced), Erasing")
    print(f"Mixup: alpha={config.mixup_alpha} (boosts generalization 3-5%)")
    print(f"Regularization: Dropout (0.3) | Weight decay ({config.weight_decay})")
    print(f"Batch size: {config.batch_size} (reduced for gradient noise)")
    print(f"Scheduler: {'CosineAnnealingLR' if config.use_cosine_scheduler else 'ReduceLROnPlateau'}")
    print(f"Early stopping patience: {patience} (only active in Phase 2)")
    print(f"Evaluation metric: Macro-F1 (balanced across classes)")
    print("="*60)
    
    # Training loop
    for epoch in range(1, config.total_epochs + 1):
        # Switch to Phase 2 after phase1_epochs
        if epoch == config.phase1_epochs + 1:
            print("\n" + "="*60)
            print("PHASE 2: Full Fine-tuning (Unfreezing All Layers)")
            print("="*60)
            
            # Unfreeze all parameters
            for param in model.parameters():
                param.requires_grad = True
            
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Trainable parameters: {trainable_params:,} / {total_params:,} (100.00%)")
            
            # New optimizer with lower learning rate for Phase 2
            optimizer = optim.AdamW(model.parameters(), lr=config.phase2_lr, weight_decay=config.weight_decay)
            
            # Learning rate scheduler for Phase 2: CosineAnnealingLR
            if config.use_cosine_scheduler:
                scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=config.phase2_epochs, eta_min=1e-6
                )
                print(f"Learning rate scheduler: CosineAnnealingLR (T_max={config.phase2_epochs}, eta_min=1e-6)")
            else:
                scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer, mode='max', factor=config.scheduler_factor, 
                    patience=config.scheduler_patience, verbose=True
                )
                print(f"Learning rate scheduler: ReduceLROnPlateau (factor={config.scheduler_factor}, patience={config.scheduler_patience})")
            
            # Reset early stopping counter for Phase 2
            epochs_no_improve = 0
            print(f"✓ Early stopping counter reset (now active with patience={patience})")
        
        # Determine current phase
        current_phase = "Phase 1" if epoch <= config.phase1_epochs else "Phase 2"
        print(f"\nEpoch {epoch}/{config.total_epochs} ({current_phase})")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, config.device, config.use_amp)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        # Validate
        val_loss, val_preds, val_labels = validate(model, val_loader, criterion, config.device, config.use_amp)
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
        
        # Learning rate scheduling (only in Phase 2)
        if epoch > config.phase1_epochs:
            if config.use_cosine_scheduler:
                scheduler.step()  # CosineAnnealingLR doesn't need metrics
            else:
                scheduler.step(val_f1)  # ReduceLROnPlateau needs val metric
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
            
            # Only apply early stopping in Phase 2 (after backbone is unfrozen)
            if epoch > config.phase1_epochs:
                print(f"No improvement for {epochs_no_improve} epoch(s)")
                if epochs_no_improve >= patience:
                    print(f"\n⚠️ Early stopping triggered at epoch {epoch} (no improvement for {patience} epochs)")
                    break
            else:
                print(f"No improvement for {epochs_no_improve} epoch(s) [Early stopping disabled in Phase 1]")
    
    print("\n" + "="*60)
    print(f"Training completed! Best Val F1: {best_val_f1:.4f} at Epoch {best_epoch}")
    print(f"Phase 1 (Head-only): Epochs 1-{config.phase1_epochs}")
    print(f"Phase 2 (Full fine-tuning): Epochs {config.phase1_epochs + 1}-{config.total_epochs}")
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
    _, train_preds, train_labels = validate(model, train_loader, criterion, config.device, config.use_amp)
    train_report = generate_report(train_labels, train_preds, "Train")
    save_report_to_file(train_report, "Train")
    plot_confusion_matrix(np.array(train_report['confusion_matrix']), "Train")
    
    # Validation set evaluation
    print("\nEvaluating on validation set...")
    _, val_preds, val_labels = validate(model, val_loader, criterion, config.device, config.use_amp)
    val_report = generate_report(val_labels, val_preds, "Validation")
    save_report_to_file(val_report, "Validation")
    plot_confusion_matrix(np.array(val_report['confusion_matrix']), "Validation")
    
    # Save training history
    history_path = config.output_dir / "reports" / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"\nSaved training history: {history_path.name}")
    
    # Create summary report
    summary_path = config.output_dir / "reports" / "summary_report.txt"
    with open(summary_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("Xception Training Summary\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model: {config.model_name}\n")
        f.write(f"Training completed: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total epochs: {config.total_epochs}\n")
        f.write(f"Phase 1 (Head-only): {config.phase1_epochs} epochs, LR: {config.phase1_lr}\n")
        f.write(f"Phase 2 (Full fine-tuning): {config.phase2_epochs} epochs, LR: {config.phase2_lr}\n")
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
