import os
import warnings

# Suppress TensorFlow warnings (not used in this script)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Suppress h5py version warnings
warnings.filterwarnings('ignore', category=UserWarning, module='h5py')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import torchvision.transforms.v2 as T
from transformers import ViTForImageClassification, ViTImageProcessor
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

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Enable cuDNN auto-tuner for faster convolutions
torch.backends.cudnn.benchmark = True

# Configuration
class Config:
    data_dir = Path(r"c:\Documents\Research\Cancer2\Balanced")
    output_dir = Path(r"c:\Documents\Research\Cancer2\VIT_RESULTS_BALANCED")
    model_name = "google/vit-base-patch16-224"
    
    # Training hyperparameters
    # Phase 1: Head-only training (epochs 1-20)
    phase1_epochs = 10
    phase1_lr = 2e-3  # Reduced from 5e-2 for stability
    
    # Phase 2: Full fine-tuning (epochs 21-100)
    phase2_epochs = 50
    phase2_lr = 1e-3  # Reduced from 2e-2 for stability
    
    total_epochs = phase1_epochs + phase2_epochs  # 100 total
    batch_size = 64
    grad_accum_steps = 1  # Set to >1 if OOM (e.g., 4 for effective batch=256)
    weight_decay = 0.30 # Increased for better regularization
    val_split = 0.01  # 1% validation split
    
    # Learning rate scheduler (warmup + cosine annealing)
    use_warmup = True
    warmup_epochs = 5  # Linear warmup for first 5 epochs
    scheduler_type = "cosine"  # "cosine" or "reduce_on_plateau"
    scheduler_factor = 0.5  # Only for reduce_on_plateau
    scheduler_patience = 3  # Only for reduce_on_plateau
    
    # Early stopping
    early_stop_patience = 74  # Stop if no improvement for 67 epochs
    
    # Performance optimizations
    num_workers = 4  # Parallel data loading
    use_amp = True  # Mixed precision training
    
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
    def __init__(self, image_paths, labels, processor, augment=False):
        self.image_paths = image_paths
        self.labels = labels
        self.processor = processor
        self.augment = augment
        
        # Enhanced augmentation to reduce overfitting and improve generalization
        if augment:
            self.aug_transform = T.Compose([
                T.Resize((256, 256)),  # Resize larger for random crop
                T.RandomCrop((224, 224)),  # Random crop for better generalization
                T.RandomHorizontalFlip(0.5),
                T.RandomVerticalFlip(0.3),  # Medical images can be flipped vertically
                T.RandomRotation(15),  # Slightly more rotation
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05),
                T.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Small translations
                T.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),  # Random blur
            ])
        else:
            self.aug_transform = T.Compose([
                T.Resize((224, 224))
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Apply augmentation if training
        if self.aug_transform:
            image = self.aug_transform(image)
        
        # Process image for ViT
        inputs = self.processor(images=image, return_tensors="pt")
        pixel_values = inputs['pixel_values'].squeeze(0)
        
        label = self.labels[idx]
        
        return pixel_values, label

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
    
    # Calculate steps per epoch
    steps_per_epoch = int(np.ceil(len(train_paths) / config.batch_size))
    effective_steps_per_epoch = int(np.ceil(steps_per_epoch / config.grad_accum_steps))
    print(f"\nTraining configuration:")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Gradient accumulation steps: {config.grad_accum_steps}")
    print(f"  Effective batch size: {config.batch_size * config.grad_accum_steps}")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Optimizer updates per epoch: {effective_steps_per_epoch}")
    
    # Print class distribution
    for split_name, split_labels in [("Train", train_labels), ("Val", val_labels)]:
        print(f"\n{split_name} distribution:")
        for idx, class_name in enumerate(config.class_names):
            count = np.sum(split_labels == idx)
            percentage = 100 * count / len(split_labels)
            print(f"  {class_name}: {count} ({percentage:.1f}%)")
    
    return (train_paths, train_labels), (val_paths, val_labels)

# Create data loaders
def create_dataloaders(train_data, val_data, processor):
    train_paths, train_labels = train_data
    val_paths, val_labels = val_data
    
    train_dataset = MammogramDataset(train_paths, train_labels, processor, augment=True)
    val_dataset = MammogramDataset(val_paths, val_labels, processor, augment=False)
    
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

# Training function with mixed precision and gradient accumulation
def train_epoch(model, train_loader, criterion, optimizer, device, scaler, grad_accum_steps=1):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    optimizer.zero_grad()
    
    pbar = tqdm(train_loader, desc="Training")
    for step, (pixel_values, labels) in enumerate(pbar):
        pixel_values = pixel_values.to(device)
        labels = labels.to(device).long()
        
        # Mixed precision context
        with torch.amp.autocast('cuda', enabled=scaler is not None):
            outputs = model(pixel_values=pixel_values)
            logits = outputs.logits
            loss = criterion(logits, labels)
            # Scale loss for gradient accumulation
            loss = loss / grad_accum_steps
        
        # Backward pass
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        
        # Optimizer step every grad_accum_steps
        if (step + 1) % grad_accum_steps == 0:
            if scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()
        
        running_loss += loss.item() * grad_accum_steps  # Undo scaling for logging
        _, predicted = torch.max(logits, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item() * grad_accum_steps, 'acc': 100 * correct / total})
    
    # Handle any remaining accumulated gradients
    if (step + 1) % grad_accum_steps != 0:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

# Validation function with mixed precision
def validate(model, val_loader, criterion, device, scaler=None):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation")
        for pixel_values, labels in pbar:
            pixel_values = pixel_values.to(device)
            labels = labels.to(device).long()
            
            # Mixed precision context
            with torch.amp.autocast('cuda', enabled=scaler is not None):
                outputs = model(pixel_values=pixel_values)
                logits = outputs.logits
                loss = criterion(logits, labels)
            
            running_loss += loss.item()
            
            _, predicted = torch.max(logits, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({'loss': loss.item()})
    
    epoch_loss = running_loss / len(val_loader)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    return epoch_loss, all_preds, all_labels

# Warmup learning rate scheduler
def get_warmup_lr(base_lr, current_epoch, warmup_epochs):
    """Linear warmup from 0 to base_lr over warmup_epochs."""
    if current_epoch < warmup_epochs:
        return base_lr * (current_epoch + 1) / warmup_epochs
    return base_lr

# Generate comprehensive report
def generate_report(y_true, y_pred, split_name, epoch=None):
    print(f"\n{'='*60}")
    print(f"{split_name} Results" + (f" - Epoch {epoch}" if epoch else ""))
    print(f"{'='*60}")
    
    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred)
    
    # Weighted metrics
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # Macro metrics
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
    
    # Per-class metrics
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
    
    # Confusion Matrix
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
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # Loss plot
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0, 0].set_title('Training and Validation Loss', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy plot
    axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='Train Accuracy', linewidth=2)
    axes[0, 1].plot(epochs, history['val_acc'], 'r-', label='Val Accuracy', linewidth=2)
    axes[0, 1].set_title('Training and Validation Accuracy', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning Rate plot
    axes[0, 2].plot(epochs, history['learning_rate'], 'g-', linewidth=2)
    axes[0, 2].set_title('Learning Rate Schedule', fontsize=12, fontweight='bold')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Learning Rate')
    axes[0, 2].set_yscale('log')
    axes[0, 2].grid(True, alpha=0.3)
    
    # F1 Score plot
    axes[1, 0].plot(epochs, history['val_f1'], 'purple', label='Val F1-Score', linewidth=2)
    axes[1, 0].set_title('Validation F1-Score', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('F1-Score')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Precision and Recall plot
    axes[1, 1].plot(epochs, history['val_precision'], 'c-', label='Val Precision', linewidth=2)
    axes[1, 1].plot(epochs, history['val_recall'], 'm-', label='Val Recall', linewidth=2)
    axes[1, 1].set_title('Validation Precision and Recall', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Train-Val Gap plot
    train_val_gap = [train - val for train, val in zip(history['train_acc'], history['val_acc'])]
    axes[1, 2].plot(epochs, train_val_gap, 'orange', linewidth=2)
    axes[1, 2].axhline(y=0, color='k', linestyle='--', alpha=0.3)
    axes[1, 2].set_title('Train-Val Accuracy Gap', fontsize=12, fontweight='bold')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Gap (%)')
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(config.output_dir / "plots" / "training_history.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved training history plot")

# Save report to file
def save_report_to_file(report_data, split_name):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save as JSON
    json_path = config.output_dir / "reports" / f"{split_name.lower()}_report_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(report_data, f, indent=4)
    print(f"Saved JSON report: {json_path.name}")
    
    # Save as text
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
    
    # Save as CSV for per-class metrics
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
    print("ViT-Base-Patch16-224 Training for Mammogram Classification")
    print("="*60)
    
    # Load data
    train_data, val_data = load_data()
    
    # Load ViT processor and model
    print("\nLoading ViT model and processor...")
    processor = ViTImageProcessor.from_pretrained(config.model_name)
    model = ViTForImageClassification.from_pretrained(
        config.model_name,
        num_labels=len(config.class_names),
        ignore_mismatched_sizes=True
    )
    model = model.to(config.device)
    print(f"Model loaded: {config.model_name}")
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader = create_dataloaders(train_data, val_data, processor)
    
    # PHASE 1: Head-only training (freeze backbone)
    print("\n" + "="*60)
    print("PHASE 1: Training Classification Head Only")
    print("="*60)
    print(f"Freezing all backbone layers...")
    
    # Freeze all parameters except classification head
    for name, param in model.named_parameters():
        if 'classifier' not in name:
            param.requires_grad = False
        else:
            param.requires_grad = True
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    
    # Loss and optimizer for Phase 1
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing to reduce overconfidence
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), 
                           lr=config.phase1_lr, weight_decay=config.weight_decay)
    
    # Mixed precision scaler
    scaler = torch.amp.GradScaler('cuda') if config.use_amp else None
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_precision': [],
        'val_recall': [],
        'val_f1': [],
        'learning_rate': []
    }
    
    best_val_f1 = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    patience = config.early_stop_patience
    
    print("\n" + "="*60)
    print("Starting Training (Two-Phase Strategy with Improved Scheduling)")
    print(f"Label smoothing: 0.1 | Weight decay: {config.weight_decay}")
    print(f"Early stopping patience: {patience}")
    print(f"Warmup: {config.use_warmup} ({'first ' + str(config.warmup_epochs) + ' epochs' if config.use_warmup else 'disabled'})")
    print(f"Scheduler: {config.scheduler_type}")
    print("="*60)
    
    # Training loop
    for epoch in range(1, config.total_epochs + 1):
        # Switch to Phase 2 after phase1_epochs
        if epoch == config.phase1_epochs + 1:
            print("\n" + "="*60)
            print("PHASE 2: Full Fine-tuning (Unfreezing Backbone)")
            print("="*60)
            
            # Unfreeze all parameters
            for param in model.parameters():
                param.requires_grad = True
            
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            print(f"Trainable parameters: {trainable_params:,} / {total_params:,} (100.00%)")
            
            # New optimizer with lower learning rate for Phase 2
            base_lr = config.phase2_lr
            optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=config.weight_decay)
            
            # Learning rate scheduler for Phase 2
            if config.scheduler_type == "cosine":
                # Cosine annealing from phase2_lr to 0 over remaining epochs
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
        
        # Determine current phase
        current_phase = "Phase 1" if epoch <= config.phase1_epochs else "Phase 2"
        
        # Apply warmup in Phase 1 if enabled
        if epoch <= config.phase1_epochs and config.use_warmup:
            warmup_lr = get_warmup_lr(config.phase1_lr, epoch - 1, config.warmup_epochs)
            for param_group in optimizer.param_groups:
                param_group['lr'] = warmup_lr
        
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f"\nEpoch {epoch}/{config.total_epochs} ({current_phase}) | LR: {current_lr:.2e}")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, config.device, scaler, config.grad_accum_steps
        )
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['learning_rate'].append(current_lr)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        # Validate
        val_loss, val_preds, val_labels = validate(model, val_loader, criterion, config.device, scaler)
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
        
        # Learning rate scheduling (only in Phase 2, after warmup)
        if epoch > config.phase1_epochs:
            if config.scheduler_type == "cosine":
                scheduler.step()
            else:
                scheduler.step(val_f1)
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0  # Reset counter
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
    _, train_preds, train_labels = validate(model, train_loader, criterion, config.device, scaler)
    train_report = generate_report(train_labels, train_preds, "Train")
    save_report_to_file(train_report, "Train")
    plot_confusion_matrix(np.array(train_report['confusion_matrix']), "Train")
    
    # Validation set evaluation
    print("\nEvaluating on validation set...")
    _, val_preds, val_labels = validate(model, val_loader, criterion, config.device, scaler)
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
        f.write("ViT-Base-Patch16-224 Training Summary\n")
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
