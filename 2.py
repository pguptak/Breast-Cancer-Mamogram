import warnings
warnings.filterwarnings('ignore', message='h5py is running against HDF5')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
# torchvision.transforms.v2 kept if you want v2 but we'll use legacy transforms for clarity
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

# Enable cuDNN auto-tuner for faster convs when input sizes are stable
torch.backends.cudnn.benchmark = True

# -------------------------
# Configuration
# -------------------------
class Config:
    data_dir = Path(r"c:\Documents\Research\Cancer2\Dataset\ORIGINAL_IMAGES")
    output_dir = Path(r"c:\Documents\Research\Cancer2\VIT_PEFT_LORA_RESULTS_AI_ORIGINAL")
    model_name = "ViT-Base-Patch16-224"

    # Training hyperparameters - Single-phase with PEFT (LoRA)
    total_epochs = 40
    learning_rate = 1e-4  # typical for LoRA
    batch_size = 16
    weight_decay = 0.01
    val_split = 0.05

    # LoRA configuration (increased capacity)
    use_lora = True
    lora_r = 16  # increased from 8 -> 16
    lora_alpha = 32  # increased from 16 -> 32
    lora_dropout = 0.1
    lora_target_modules = [
        "query",
        "key",
        "value",
        "attention.output.dense",
        "intermediate.dense",
        "output.dense",
    ]

    # Learning rate scheduler
    use_cosine_scheduler = True
    warmup_epochs = 2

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

# ImageNet normalization (3-channel)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# -------------------------
# Dataset
# -------------------------
class MammogramDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None, normalize=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.normalize = normalize  # normalize is applied after repeating to 3 channels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        # read grayscale ('L')
        image = Image.open(img_path).convert('L')

        if self.transform:
            image = self.transform(image)  # => tensor shape [1, H, W] after ToTensor

        # If transform produced a PIL image (rare here) convert:
        # (we assume transform includes ToTensor)

        # ensure shape [C,H,W], C==1 for grayscale
        if isinstance(image, torch.Tensor):
            # if single-channel, repeat to 3 channels
            if image.shape[0] == 1:
                image = image.repeat(3, 1, 1)  # becomes [3,H,W]
        else:
            # fallback: convert to tensor then repeat
            image = transforms.ToTensor()(image).repeat(3, 1, 1)

        # apply ImageNet normalization (3-channel)
        if self.normalize:
            image = self.normalize(image)

        label = int(self.labels[idx])
        return image, label

# -------------------------
# Data loading & preprocessing
# -------------------------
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
    image_paths = np.array(image_paths)
    labels = np.array(labels)

    if len(image_paths) == 0:
        raise RuntimeError(f"No images found in {config.data_dir}. Check path.")

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        image_paths, labels,
        test_size=config.val_split,
        random_state=42,
        stratify=labels
    )

    print(f"\nData split:")
    print(f"Train: {len(train_paths)} images")
    print(f"Val: {len(val_paths)} images")

    for split_name, split_labels in [("Train", train_labels), ("Val", val_labels)]:
        print(f"\n{split_name} distribution:")
        for idx, class_name in enumerate(config.class_names):
            count = np.sum(split_labels == idx)
            print(f"  {class_name}: {count}")

    class_counts = np.bincount(train_labels, minlength=len(config.class_names))
    class_counts_safe = np.where(class_counts == 0, 1, class_counts)
    total_samples = len(train_labels)
    class_weights = total_samples / (len(class_counts_safe) * class_counts_safe)
    class_weights = torch.FloatTensor(class_weights)

    print(f"\nClass weights:")
    for idx, class_name in enumerate(config.class_names):
        print(f"  {class_name}: {class_weights[idx]:.4f}")

    return (train_paths, train_labels), (val_paths, val_labels), class_weights

# -------------------------
# Transforms
# -------------------------
from torchvision.transforms import InterpolationMode

def get_transforms(augment=False):
    if augment:
        return transforms.Compose([
            transforms.Resize((config.image_size, config.image_size)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.RandomRotation(10, interpolation=InterpolationMode.BILINEAR),
            transforms.ToTensor(),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((config.image_size, config.image_size)),
            transforms.ToTensor(),
        ])

# -------------------------
# Dataloaders
# -------------------------
def create_dataloaders(train_data, val_data):
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    train_paths, train_labels = train_data
    val_paths, val_labels = val_data

    train_dataset = MammogramDataset(train_paths, train_labels, transform=get_transforms(augment=True), normalize=normalize)
    val_dataset = MammogramDataset(val_paths, val_labels, transform=get_transforms(augment=False), normalize=normalize)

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

# -------------------------
# Training / Validation (unchanged)
# -------------------------
def train_epoch(model, train_loader, criterion, optimizer, device, scaler=None, use_amp=True):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc="Training", leave=False)
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device).long()

        optimizer.zero_grad()

        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type=device.type):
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

        running_loss += float(loss.item())
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        pbar.set_postfix({'loss': f"{loss.item():.4f}", 'acc': f"{100 * correct / total:.2f}%"})

    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total

    return epoch_loss, epoch_acc

def validate(model, val_loader, criterion, device, use_amp=True):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Validation", leave=False)
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device).long()

            if use_amp:
                with torch.amp.autocast(device_type=device.type):
                    outputs = model(pixel_values=images).logits
                    loss = criterion(outputs, labels)
            else:
                outputs = model(pixel_values=images).logits
                loss = criterion(outputs, labels)

            running_loss += float(loss.item())

            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

    epoch_loss = running_loss / len(val_loader)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    return epoch_loss, all_preds, all_labels

# -------------------------
# Reporting & plotting (unchanged)
# -------------------------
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
    report_dict = classification_report(y_true, y_pred, target_names=config.class_names, output_dict=True, zero_division=0)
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

# -------------------------
# Main training function
# -------------------------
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
        ...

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

    # Improved classifier head (deeper)
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.config.hidden_size, model.config.hidden_size // 2),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(model.config.hidden_size // 2, len(config.class_names))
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
            task_type="FEATURE_EXTRACTION"
        )

        model = get_peft_model(model, lora_config)
        try:
            model.print_trainable_parameters()
        except Exception:
            pass
        print(f"✓ LoRA applied: r={config.lora_r}, alpha={config.lora_alpha}, dropout={config.lora_dropout}")
        print(f"✓ Target modules: {config.lora_target_modules}")

    model = model.to(config.device)

    # Create data loaders
    print("\nCreating data loaders...")
    train_loader, val_loader = create_dataloaders(train_data, val_data)

    # Setup criterion, optimizer, scheduler
    print("\n" + "="*60)
    print("Training Configuration")
    print("="*60)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    # Warmup + Cosine scheduler (SequentialLR)
    scheduler = None
    if config.use_cosine_scheduler:
        try:
            warmup_epochs = config.warmup_epochs
            # Linear warmup from 0.1x -> 1.0x
            warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=(config.total_epochs - warmup_epochs), eta_min=1e-6)
            scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs])
        except Exception:
            # fallback: simple CosineAnnealingLR without explicit warmup
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.total_epochs, eta_min=1e-6)

    print(f"Optimizer: AdamW (LR={config.learning_rate}, weight_decay={config.weight_decay})")
    print(f"Scheduler: {'Warmup+CosineAnnealingLR' if scheduler is not None else 'None'}")
    print(f"Loss: CrossEntropyLoss + Label Smoothing (0.1)")
    print(f"Epochs: {config.total_epochs}")
    print(f"Early stopping patience: {config.early_stopping_patience}")

    # History
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': []
    }

    best_val_f1 = 0.0
    best_epoch = 0
    epochs_no_improve = 0

    scaler = None
    if config.use_amp:
        if config.device.type == 'cuda':
            scaler = torch.amp.GradScaler()
        else:
            scaler = None

    print("\n" + "="*60)
    print("Starting Training")
    print("="*60)

    # Training loop
    for epoch in range(1, config.total_epochs + 1):
        print(f"\nEpoch {epoch}/{config.total_epochs}")
        print("-" * 60)

        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, config.device, scaler=scaler, use_amp=config.use_amp)
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")

        val_loss, val_preds, val_labels = validate(model, val_loader, criterion, config.device, use_amp=config.use_amp)
        history['val_loss'].append(val_loss)

        val_acc = accuracy_score(val_labels, val_preds) * 100
        val_f1 = f1_score(val_labels, val_preds, average='weighted', zero_division=0)

        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)

        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, Val F1: {val_f1:.4f}")

        if scheduler is not None:
            # step scheduler (SequentialLR works with step())
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            print(f"Learning rate: {current_lr:.2e}")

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
            if epochs_no_improve >= config.early_stopping_patience:
                print(f"\n⚠️ Early stopping at epoch {epoch}")
                break

    print("\n" + "="*60)
    print(f"Training completed!")
    print(f"Best Val F1: {best_val_f1:.4f} at Epoch {best_epoch}")
    print("="*60)

    # Plot history
    plot_training_history(history)

    # Final evaluation - load best model
    print("\nLoading best model...")
    checkpoint = torch.load(config.output_dir / "models" / "best_model.pth", map_location=config.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from epoch {checkpoint['epoch']} with Val F1: {checkpoint.get('val_f1', 0):.4f}")

    print("\nFinal Evaluation:")
    _, train_preds, train_labels = validate(model, train_loader, criterion, config.device, use_amp=config.use_amp)
    train_report = generate_report(train_labels, train_preds, "Train")
    save_report_to_file(train_report, "Train")
    plot_confusion_matrix(np.array(train_report['confusion_matrix']), "Train")

    _, val_preds, val_labels = validate(model, val_loader, criterion, config.device, use_amp=config.use_amp)
    val_report = generate_report(val_labels, val_preds, "Validation")
    save_report_to_file(val_report, "Validation")
    plot_confusion_matrix(np.array(val_report['confusion_matrix']), "Validation")

    # Save training history json
    history_path = config.output_dir / "reports" / "training_history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=4)
    print(f"\nSaved training history: {history_path.name}")

    # Create summary report
    summary_path = config.output_dir / "reports" / "summary_report.txt"
    with open(summary_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("ViT PEFT (LoRA) Training Summary\n")
        f.write("="*60 + "\n\n")
        f.write(f"Model: {config.model_name}\n")
        f.write(f"Training method: PEFT (LoRA)\n" if config.use_lora else "Training method: Full fine-tune\n")
        f.write(f"LoRA config: r={config.lora_r}, alpha={config.lora_alpha}, dropout={config.lora_dropout}\n")
        f.write(f"Total epochs: {config.total_epochs}\n")
        f.write(f"Best epoch: {best_epoch}\n")
        f.write(f"Best validation F1: {best_val_f1:.4f}\n\n")
        f.write(f"Dataset Information:\n")
        f.write(f"  Classes: {', '.join(config.class_names)}\n")
        f.write(f"  Train samples: {len(train_data[0])}\n")
        f.write(f"  Validation samples: {len(val_data[0])}\n\n")
        f.write(f"Final Performance:\n")
        f.write(f"  Train - Acc: {train_report['accuracy']:.4f}, F1: {train_report['f1_weighted']:.4f}\n")
        f.write(f"  Val   - Acc: {val_report['accuracy']:.4f}, F1: {val_report['f1_weighted']:.4f}\n")

    print(f"\nSaved summary: {summary_path.name}")
    print(f"Output directory: {config.output_dir}")

if __name__ == "__main__":
    # Required for Windows multiprocessing with DataLoader workers
    import multiprocessing
    multiprocessing.freeze_support()
    main()
