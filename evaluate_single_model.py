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
import timm
from torchvision import models

# ==================== CONFIGURATION - CHANGE ONLY THIS SECTION ====================

# 1. SET YOUR MODEL PATH HERE
MODEL_PATH = Path(r"c:\Documents\Research\Cancer2\Results\Mobilenet\MOBILENETV2_RESULTS\models\best_model.pth")

# 2. SET YOUR MODEL TYPE (choose one: "vit", "mobilenet", "densenet", "xception")
MODEL_TYPE = "mobilenet"

# 3. SET YOUR MODEL NAME (for reports)
MODEL_NAME = "MobileNet"

# 4. SET YOUR TEST DATA PATH
TEST_DATA_DIR = Path(r"c:\Documents\Research\Cancer2\Test_IMAGES")

# 5. OUTPUT DIRECTORY FOR RESULTS
OUTPUT_DIR = Path(r"c:\Documents\Research\Cancer2\TEST_EVALUATION_RESULTS\mobilenet_results_test")

# ===================================================================================

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Configuration
class Config:
    model_path = MODEL_PATH
    model_type = MODEL_TYPE
    model_name = MODEL_NAME
    test_dir = TEST_DATA_DIR
    output_dir = OUTPUT_DIR
    
    batch_size = 16
    num_workers = 4
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    class_names = ["Benign_calcified", "Benign_mass", "Malignant_calcified", "Malignant_mass"]
    
    def __init__(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "reports").mkdir(exist_ok=True)
        (self.output_dir / "plots").mkdir(exist_ok=True)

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

# Load test data
def load_test_data():
    print("\nLoading test data...")
    image_paths = []
    labels = []
    
    for idx, class_name in enumerate(config.class_names):
        class_dir = config.test_dir / class_name
        if class_dir.exists():
            class_images = list(class_dir.glob("*.jpg")) + list(class_dir.glob("*.png"))
            
            print(f"{class_name}: {len(class_images)} images")
            
            image_paths.extend(class_images)
            labels.extend([idx] * len(class_images))
        else:
            print(f"⚠️ Warning: {class_name} folder not found!")
    
    if len(image_paths) == 0:
        raise ValueError("No test images found! Please check TEST_DATA_DIR path.")
        
    print(f"\nTotal test images: {len(image_paths)}")
    return np.array(image_paths), np.array(labels)

# Data transforms based on model type
def get_transforms():
    if config.model_type == "vit":
        size = 224
        normalize = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    elif config.model_type == "xception":
        size = 299
        normalize = T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    else:  # mobilenet, densenet
        size = 224
        normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    return T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        normalize
    ])

# Load model based on type
def load_model():
    print(f"\nLoading {config.model_name} model...")
    
    if config.model_type == "vit":
        from transformers import ViTForImageClassification
        model = ViTForImageClassification.from_pretrained(
            'google/vit-base-patch16-224',
            num_labels=len(config.class_names),
            ignore_mismatched_sizes=True
        )
    
    elif config.model_type == "mobilenet":
        model = models.mobilenet_v2(pretrained=False)
        num_features = model.classifier[1].in_features
        # MobileNet was trained with expanded classifier
        model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, len(config.class_names))
        )
    
    elif config.model_type == "densenet":
        model = models.densenet121(pretrained=False)
        num_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, len(config.class_names))
        )
    
    elif config.model_type == "xception":
        model = timm.create_model('xception', pretrained=False, num_classes=len(config.class_names))
        num_features = model.get_classifier().in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, len(config.class_names))
        )
    
    else:
        raise ValueError(f"Unknown model type: {config.model_type}")
    
    # Load checkpoint
    if not config.model_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {config.model_path}")
    
    checkpoint = torch.load(config.model_path, map_location=config.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    print(f"✓ Model F1 score during training: {checkpoint.get('val_f1', 'N/A'):.4f}" if 'val_f1' in checkpoint else "")
    
    return model.to(config.device)

# Evaluation function
def evaluate_model(model, data_loader):
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        pbar = tqdm(data_loader, desc="Evaluating")
        for images, labels in pbar:
            images = images.to(config.device)
            labels = labels.to(config.device).long()
            
            if config.model_type == "vit":
                outputs = model(images).logits
            else:
                outputs = model(images)
            
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probabilities.cpu().numpy())
    
    return np.array(all_preds), np.array(all_labels), np.array(all_probs)

# Generate comprehensive report
def generate_report(y_true, y_pred, y_probs):
    print(f"\n{'='*60}")
    print(f"{config.model_name} - Test Set Results")
    print(f"{'='*60}")
    
    accuracy = accuracy_score(y_true, y_pred)
    
    precision_weighted = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    recall_weighted = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    precision_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    print(f"\n{'='*60}")
    print(f"OVERALL METRICS")
    print(f"{'='*60}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print(f"\n{'='*60}")
    print(f"WEIGHTED METRICS (by class support)")
    print(f"{'='*60}")
    print(f"Precision: {precision_weighted:.4f}")
    print(f"Recall:    {recall_weighted:.4f}")
    print(f"F1-Score:  {f1_weighted:.4f}")
    
    print(f"\n{'='*60}")
    print(f"MACRO METRICS (balanced across classes)")
    print(f"{'='*60}")
    print(f"Precision: {precision_macro:.4f}")
    print(f"Recall:    {recall_macro:.4f}")
    print(f"F1-Score:  {f1_macro:.4f}")
    
    print(f"\n{'='*60}")
    print(f"PER-CLASS METRICS")
    print(f"{'='*60}")
    report_dict = classification_report(y_true, y_pred, 
                                       target_names=config.class_names, 
                                       output_dict=True, 
                                       zero_division=0)
    
    for class_name in config.class_names:
        if class_name in report_dict:
            print(f"\n{class_name}:")
            print(f"  Precision: {report_dict[class_name]['precision']:.4f} ({report_dict[class_name]['precision']*100:.2f}%)")
            print(f"  Recall:    {report_dict[class_name]['recall']:.4f} ({report_dict[class_name]['recall']*100:.2f}%)")
            print(f"  F1-Score:  {report_dict[class_name]['f1-score']:.4f} ({report_dict[class_name]['f1-score']*100:.2f}%)")
            print(f"  Support:   {int(report_dict[class_name]['support'])} images")
    
    cm = confusion_matrix(y_true, y_pred)
    print(f"\n{'='*60}")
    print(f"CONFUSION MATRIX")
    print(f"{'='*60}")
    print("\nRows = True Label, Columns = Predicted Label\n")
    
    # Print with class names
    header = "True \\ Pred  " + "  ".join([f"{cn[:8]:>8}" for cn in config.class_names])
    print(header)
    print("-" * len(header))
    for idx, class_name in enumerate(config.class_names):
        row = f"{class_name[:12]:12} "
        row += "  ".join([f"{cm[idx][j]:8d}" for j in range(len(config.class_names))])
        print(row)
    
    return {
        'model_name': config.model_name,
        'model_type': config.model_type,
        'accuracy': accuracy,
        'precision_weighted': precision_weighted,
        'recall_weighted': recall_weighted,
        'f1_weighted': f1_weighted,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'classification_report': report_dict,
        'confusion_matrix': cm.tolist(),
        'predictions': y_pred.tolist(),
        'true_labels': y_true.tolist(),
        'probabilities': y_probs.tolist()
    }

# Save confusion matrix plot
def plot_confusion_matrix(cm):
    plt.figure(figsize=(12, 10))
    
    # Plot with counts
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=config.class_names, 
                yticklabels=config.class_names,
                cbar_kws={'label': 'Number of Predictions'})
    
    plt.title(f'Confusion Matrix - {config.model_name} (Test Set)', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    filename = f"confusion_matrix_{config.model_name.lower()}_test.png"
    plt.savefig(config.output_dir / "plots" / filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n✓ Saved confusion matrix plot: {filename}")
    
    # Plot normalized (percentages)
    plt.figure(figsize=(12, 10))
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    sns.heatmap(cm_normalized, annot=True, fmt='.2%', cmap='Blues', 
                xticklabels=config.class_names, 
                yticklabels=config.class_names,
                cbar_kws={'label': 'Percentage'})
    
    plt.title(f'Normalized Confusion Matrix - {config.model_name} (Test Set)', fontsize=14, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    filename_norm = f"confusion_matrix_normalized_{config.model_name.lower()}_test.png"
    plt.savefig(config.output_dir / "plots" / filename_norm, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved normalized confusion matrix: {filename_norm}")

# Plot per-class metrics
def plot_per_class_metrics(report_data):
    classes = config.class_names
    metrics_names = ['Precision', 'Recall', 'F1-Score']
    
    # Extract metrics
    precisions = [report_data['classification_report'][cls]['precision'] for cls in classes]
    recalls = [report_data['classification_report'][cls]['recall'] for cls in classes]
    f1_scores = [report_data['classification_report'][cls]['f1-score'] for cls in classes]
    
    # Create bar plot
    x = np.arange(len(classes))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    bars1 = ax.bar(x - width, precisions, width, label='Precision', alpha=0.8, color='#1f77b4')
    bars2 = ax.bar(x, recalls, width, label='Recall', alpha=0.8, color='#ff7f0e')
    bars3 = ax.bar(x + width, f1_scores, width, label='F1-Score', alpha=0.8, color='#2ca02c')
    
    ax.set_xlabel('Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title(f'Per-Class Performance - {config.model_name} (Test Set)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    add_labels(bars1)
    add_labels(bars2)
    add_labels(bars3)
    
    plt.tight_layout()
    
    filename = f"per_class_metrics_{config.model_name.lower()}_test.png"
    plt.savefig(config.output_dir / "plots" / filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved per-class metrics plot: {filename}")

# Save detailed reports
def save_reports(report_data):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # JSON report (complete data including predictions)
    json_path = config.output_dir / "reports" / f"{config.model_name.lower()}_test_report_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(report_data, f, indent=4)
    print(f"✓ Saved JSON report: {json_path.name}")
    
    # Text report (human-readable)
    txt_path = config.output_dir / "reports" / f"{config.model_name.lower()}_test_report_{timestamp}.txt"
    with open(txt_path, 'w') as f:
        f.write(f"{'='*60}\n")
        f.write(f"{config.model_name} - Test Set Evaluation Report\n")
        f.write(f"{'='*60}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Model Path: {config.model_path}\n")
        f.write(f"Model Type: {config.model_type}\n")
        f.write(f"Test Data: {config.test_dir}\n")
        f.write(f"\n{'='*60}\n")
        f.write(f"OVERALL METRICS\n")
        f.write(f"{'='*60}\n")
        f.write(f"Accuracy: {report_data['accuracy']:.4f} ({report_data['accuracy']*100:.2f}%)\n")
        f.write(f"\n{'='*60}\n")
        f.write(f"WEIGHTED METRICS\n")
        f.write(f"{'='*60}\n")
        f.write(f"Precision: {report_data['precision_weighted']:.4f}\n")
        f.write(f"Recall:    {report_data['recall_weighted']:.4f}\n")
        f.write(f"F1-Score:  {report_data['f1_weighted']:.4f}\n")
        f.write(f"\n{'='*60}\n")
        f.write(f"MACRO METRICS\n")
        f.write(f"{'='*60}\n")
        f.write(f"Precision: {report_data['precision_macro']:.4f}\n")
        f.write(f"Recall:    {report_data['recall_macro']:.4f}\n")
        f.write(f"F1-Score:  {report_data['f1_macro']:.4f}\n")
        f.write(f"\n{'='*60}\n")
        f.write(f"PER-CLASS METRICS\n")
        f.write(f"{'='*60}\n")
        
        for class_name in config.class_names:
            if class_name in report_data['classification_report']:
                cls_data = report_data['classification_report'][class_name]
                f.write(f"\n{class_name}:\n")
                f.write(f"  Precision: {cls_data['precision']:.4f} ({cls_data['precision']*100:.2f}%)\n")
                f.write(f"  Recall:    {cls_data['recall']:.4f} ({cls_data['recall']*100:.2f}%)\n")
                f.write(f"  F1-Score:  {cls_data['f1-score']:.4f} ({cls_data['f1-score']*100:.2f}%)\n")
                f.write(f"  Support:   {int(cls_data['support'])} images\n")
        
        f.write(f"\n{'='*60}\n")
        f.write(f"CONFUSION MATRIX\n")
        f.write(f"{'='*60}\n")
        f.write("\nRows = True Label, Columns = Predicted Label\n\n")
        cm = np.array(report_data['confusion_matrix'])
        
        header = "True \\ Pred  " + "  ".join([f"{cn[:8]:>8}" for cn in config.class_names])
        f.write(header + "\n")
        f.write("-" * len(header) + "\n")
        for idx, class_name in enumerate(config.class_names):
            row = f"{class_name[:12]:12} "
            row += "  ".join([f"{cm[idx][j]:8d}" for j in range(len(config.class_names))])
            f.write(row + "\n")
    
    print(f"✓ Saved text report: {txt_path.name}")
    
    # CSV metrics (per-class summary)
    csv_path = config.output_dir / "reports" / f"{config.model_name.lower()}_test_metrics_{timestamp}.csv"
    metrics_data = []
    for class_name in config.class_names:
        if class_name in report_data['classification_report']:
            cls_data = report_data['classification_report'][class_name]
            metrics_data.append({
                'Class': class_name,
                'Precision': f"{cls_data['precision']:.4f}",
                'Recall': f"{cls_data['recall']:.4f}",
                'F1-Score': f"{cls_data['f1-score']:.4f}",
                'Support': int(cls_data['support'])
            })
    
    # Add overall metrics
    metrics_data.append({
        'Class': '--- MACRO AVG ---',
        'Precision': f"{report_data['precision_macro']:.4f}",
        'Recall': f"{report_data['recall_macro']:.4f}",
        'F1-Score': f"{report_data['f1_macro']:.4f}",
        'Support': sum([int(report_data['classification_report'][c]['support']) for c in config.class_names])
    })
    
    metrics_data.append({
        'Class': '--- WEIGHTED AVG ---',
        'Precision': f"{report_data['precision_weighted']:.4f}",
        'Recall': f"{report_data['recall_weighted']:.4f}",
        'F1-Score': f"{report_data['f1_weighted']:.4f}",
        'Support': sum([int(report_data['classification_report'][c]['support']) for c in config.class_names])
    })
    
    df = pd.DataFrame(metrics_data)
    df.to_csv(csv_path, index=False)
    print(f"✓ Saved CSV metrics: {csv_path.name}")

# Create data loader
def create_dataloader(test_paths, test_labels):
    dataset = MammogramDataset(test_paths, test_labels, transform=get_transforms())
    
    loader = DataLoader(
        dataset, 
        batch_size=config.batch_size, 
        shuffle=False, 
        num_workers=config.num_workers,
        pin_memory=True
    )
    
    return loader

# Main evaluation function
def main():
    print(f"\n{'='*60}")
    print(f"MODEL EVALUATION SCRIPT")
    print(f"{'='*60}")
    print(f"Device: {config.device}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"Model: {config.model_name} ({config.model_type})")
    print(f"Model path: {config.model_path}")
    print(f"Test data: {config.test_dir}")
    print(f"Output: {config.output_dir}")
    print(f"{'='*60}")
    
    # Load test data
    test_paths, test_labels = load_test_data()
    
    # Load model
    model = load_model()
    
    # Create data loader
    print("\nCreating data loader...")
    test_loader = create_dataloader(test_paths, test_labels)
    
    # Evaluate
    print(f"\n{'='*60}")
    print(f"EVALUATING MODEL ON TEST SET")
    print(f"{'='*60}")
    test_preds, test_labels_eval, test_probs = evaluate_model(model, test_loader)
    
    # Generate report
    report = generate_report(test_labels_eval, test_preds, test_probs)
    
    # Save reports
    print(f"\n{'='*60}")
    print(f"SAVING REPORTS AND PLOTS")
    print(f"{'='*60}")
    save_reports(report)
    
    # Generate plots
    plot_confusion_matrix(np.array(report['confusion_matrix']))
    plot_per_class_metrics(report)
    
    # Final summary
    print(f"\n{'='*60}")
    print(f"EVALUATION COMPLETE!")
    print(f"{'='*60}")
    print(f"✓ Model: {config.model_name}")
    print(f"✓ Test Accuracy: {report['accuracy']:.4f} ({report['accuracy']*100:.2f}%)")
    print(f"✓ Test F1-Score (Macro): {report['f1_macro']:.4f}")
    print(f"✓ Test F1-Score (Weighted): {report['f1_weighted']:.4f}")
    print(f"\n✓ All reports saved to: {config.output_dir}")
    print(f"{'='*60}\n")

if __name__ == "__main__":
    # Required for Windows multiprocessing
    import multiprocessing
    multiprocessing.freeze_support()
    main()
