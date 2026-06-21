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
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
import json
from datetime import datetime
import os
from transformers import ViTForImageClassification, ViTConfig
from peft import LoraConfig, get_peft_model

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Enable cuDNN auto-tuner for faster convolutions
torch.backends.cudnn.benchmark = True

# Configuration
class Config:
    data_dir = Path(r"c:\Documents\Research\Cancer2\Dataset\ORIGINAL_IMAGES")
    output_dir = Path(r"c:\Documents\Research\Cancer2\VIT_PEFT_LORA_RESULTS2")
    model_name = "ViT-Base-Patch16-224"
    
    # Training hyperparameters - Single-phase with PEFT (LoRA)
    total_epochs = 40
    learning_rate = 1e-4  # Higher LR for LoRA training
    batch_size = 16
    weight_decay = 0.01
    val_split = 0.05
    
    # LoRA configuration
    use_lora = True
    lora_r = 8  # Rank (4-16 typical, 8 is good balance)
    lora_alpha = 16  # Scaling factor
    lora_dropout = 0.1
    lora_target_modules = ["query", "key", "value", "dense"]  # ViT attention layers
    
    # Learning rate scheduler
    use_cosine_scheduler = True
    
    # Early stopping
    early_stopping_patience = 15
    
    # Performance optimizations
    num_workers = 4
    use_amp = True  # Mixed precision training
    
    # Image settings
    image_size = 224
    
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
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        label = self.labels[idx]
        
        return image, label

# Load and prepare data
def load_data():
    print("\nLoading balanced + augmented data...")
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
    
    # Split data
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
    
    # Calculate class weights (should be nearly balanced)
    class_counts = np.bincount(train_labels)
    total_samples = len(train_labels)
    class_weights = total_samples / (len(class_counts) * class_counts)
    class_weights = torch.FloatTensor(class_weights)
    
    print(f"\nClass weights:")
    for idx, class_name in enumerate(config.class_names):
        print(f"  {class_name}: {class_weights[idx]:.4f}")
    
    return (train_paths, train_labels), (val_paths, val_labels), class_weights

# Light augmentation - dataset already contains pre-augmented images
def get_transforms(augment=False):
    if augment:
        return T.Compose([
            T.Resize((config.image_size, config.image_size)),
            T.RandomHorizontalFlip(0.5),  # Only flip for extra variety
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
    else:
        return T.Compose([
            T.Resize((config.image_size, config.image_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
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

# Training function with mixed precision
def train_epoch(model, train_loader, criterion, optimizer, device, use_amp=True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    scaler = torch.amp.GradScaler('cuda') if use_amp else None
    
    pbar = tqdm(train_loader, desc="Training")
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device).long()
        
        optimizer.zero_grad()
        
        if use_amp:
            with torch.amp.autocast('cuda'):
                outputs = model(pixel_values=images).logits
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(pixel_values=images).logits
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        pbar.set_postfix({'loss': loss.item(), 'acc': 100 * correct / total})
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    return epoch_loss, epoch_acc

# Validation function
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
                    outputs = model(pixel_values=images).logits
                    loss = criterion(outputs, labels)
            else:
                outputs = model(pixel_values=images).logits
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

# Generate report
def generate_report(y_true, y_pred, split_name, epoch=None):
    print(f"\n{'='*60}")
    print(f"{split_name} Results" + (f" - Epoch {epoch}" if epoch else ""))
    print(f"{'='*60}")
    
    accuracy = accuracy_score(y_true, y_pred)
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    print(f"\nOverall Metrics:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision_weighted:.4f}")
    print(f"  Recall: {recall_weighted:.4f}")
    print(f"  F1-Score: {f1_weighted:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
    }

# Plot training history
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
    
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(config.output_dir / "plots" / "training_history.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Saved training history plot")

# Main training function
def main():
    print(f"Using device: {config.device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    print("="*60)
    print("ViT PEFT (LoRA) Training")
    print("="*60)
    
    # Load data
    train_data, val_data, class_weights = load_data()
    class_weights = class_weights.to(config.device)
    
    # Load ViT model
    print("\n" + "="*60)
    print("Loading ViT Model")
    print("="*60)
    model = ViTForImageClassification.from_pretrained(
        'google/vit-base-patch16-224',
        num_labels=len(config.class_names),
        ignore_mismatched_sizes=True
    )
    
    # Add dropout to classifier
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(model.config.hidden_size, len(config.class_names))
    )
    
    # Apply PEFT (LoRA)
    if config.use_lora:
        print("\n" + "="*60)
        print("Applying PEFT (LoRA)")
        print("="*60)
        
        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            bias="none",
            target_modules=config.lora_target_modules,
            task_type="FEATURE_EXTRACTION",  # Correct task type for ViT
        )
        
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()
        print(f"✓ LoRA applied: r={config.lora_r}, alpha={config.lora_alpha}, dropout={config.lora_dropout}")
        print(f"✓ Target modules: {config.lora_target_modules}")
    
    model = model.to(config.device)
    
    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader = create_dataloaders(train_data, val_data)
    
    # Setup training
    print("\n" + "="*60)
    print("Training Configuration")
    print("="*60)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.total_epochs, eta_min=1e-6)
    
    print(f"Optimizer: AdamW (LR={config.learning_rate}, weight_decay={config.weight_decay})")
    print(f"Scheduler: CosineAnnealingLR")
    print(f"Loss: CrossEntropyLoss + Label Smoothing (0.1)")
    print(f"Epochs: {config.total_epochs}")
    print(f"Early stopping patience: {config.early_stopping_patience}")
    
    # Training history
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': []
    }
    
    best_val_f1 = 0.0
    best_epoch = 0
    epochs_no_improve = 0
    
    print("\n" + "="*60)
    print("Starting Training")
    print("="*60)
    
    # Training loop
    for epoch in range(1, config.total_epochs + 1):
        print(f"\nEpoch {epoch}/{config.total_epochs}")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, config.device, config.use_amp)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        
        # Validate
        val_loss, val_preds, val_labels = validate(model, val_loader, criterion, config.device, config.use_amp)
        history['val_loss'].append(val_loss)
        
        val_acc = accuracy_score(val_labels, val_preds) * 100
        val_f1 = f1_score(val_labels, val_preds, average='weighted', zero_division=0)
        
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val F1: {val_f1:.4f}")
        
        # LR scheduling
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Learning rate: {current_lr:.2e}")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_f1': val_f1,
            }, config.output_dir / "models" / "best_model.pth")
            print(f"✓ Best model saved! (F1: {val_f1:.4f})")
        else:
            epochs_no_improve += 1
            print(f"No improvement for {epochs_no_improve} epoch(s)")
            
            if epochs_no_improve >= config.early_stopping_patience:
                print(f"\n⚠️ Early stopping at epoch {epoch}")
                break
    
    print("\n" + "="*60)
    print(f"Training completed!")
    print(f"Best Val F1: {best_val_f1:.4f} at Epoch {best_epoch}")
    print("="*60)
    
    # Plot history
    plot_training_history(history)
    
    # Final evaluation
    print("\nLoading best model...")
    checkpoint = torch.load(config.output_dir / "models" / "best_model.pth")
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("\nFinal Evaluation:")
    _, train_preds, train_labels = validate(model, train_loader, criterion, config.device, config.use_amp)
    train_report = generate_report(train_labels, train_preds, "Train")
    
    _, val_preds, val_labels = validate(model, val_loader, criterion, config.device, config.use_amp)
    val_report = generate_report(val_labels, val_preds, "Validation")
    
    # Save summary
    summary_path = config.output_dir / "reports" / "summary_report.txt"
    with open(summary_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("ViT PEFT (LoRA) Training Summary\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model: {config.model_name}\n")
        f.write(f"Training method: PEFT (LoRA)\n")
        f.write(f"LoRA config: r={config.lora_r}, alpha={config.lora_alpha}, dropout={config.lora_dropout}\n")
        f.write(f"Total epochs: {config.total_epochs}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Best validation F1: {best_val_f1:.4f}\n\n")
        f.write(f"Final Performance:\n")
        f.write(f"  Train - Acc: {train_report['accuracy']:.4f}, F1: {train_report['f1_weighted']:.4f}\n")
        f.write(f"  Val   - Acc: {val_report['accuracy']:.4f}, F1: {val_report['f1_weighted']:.4f}\n")
    
    print(f"\nSaved summary: {summary_path.name}")
    print(f"Output directory: {config.output_dir}")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
