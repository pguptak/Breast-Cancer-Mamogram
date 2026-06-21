import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

fig, ax = plt.subplots(figsize=(16, 24))
ax.set_xlim(0, 10)
ax.set_ylim(0, 30)
ax.axis('off')

# Color scheme
color_start = '#4CAF50'  # Green
color_data = '#2196F3'   # Blue
color_model = '#FF9800'  # Orange
color_phase1 = '#9C27B0' # Purple
color_phase2 = '#E91E63' # Pink
color_loss = '#FFC107'   # Amber
color_inference = '#F44336'  # Red
color_eval = '#00BCD4'   # Cyan
color_end = '#4CAF50'    # Green

def add_box(ax, x, y, w, h, text, color, text_size=10, bold=False):
    """Add a rounded box with text"""
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1", 
                         edgecolor='black', facecolor=color, linewidth=2)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
           fontsize=text_size, weight=weight, wrap=True)

def add_arrow(ax, x1, y1, x2, y2, label='', style='->'):
    """Add arrow between boxes"""
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle=style, mutation_scale=20,
                           linewidth=2, color='black')
    ax.add_patch(arrow)
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x + 0.3, mid_y, label, fontsize=11, 
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

# Title
ax.text(5, 29, 'VIT_New11: Complete Training Pipeline', 
       ha='center', fontsize=24, weight='bold')
ax.text(5, 28.3, 'Hierarchical Inference with Dual-Head Architecture', 
       ha='center', fontsize=16, style='italic')

# 1. START
add_box(ax, 3.5, 26.5, 3, 0.8, 'START', color_start, 16, bold=True)
add_arrow(ax, 5, 26.5, 5, 25.8)

# 2. DATA LOADING
add_box(ax, 2, 25, 6, 1.2, 
       'Load Balanced Dataset\nBalanced_plus_Augment2\n4 Classes: Benign/Malignant × Calcified/Mass', 
       color_data, 13)
add_arrow(ax, 5, 25, 5, 24)

# 3. DATA SPLIT
add_box(ax, 2, 23, 6, 1, 
       'Train/Val Split (80/20)\nStratified by class', 
       color_data, 13)
add_arrow(ax, 5, 23, 5, 22.2)

# 4. PREPROCESSING
add_box(ax, 1, 21, 4, 1.2, 
       'Training Transform\n• Grayscale → RGB (replicate)\n• RandomAffine (8°, 4% shift)\n• HFlip (50%)\n• GaussianNoise (σ=0.01)\n• ImageNet Normalize', 
       color_data, 11)

add_box(ax, 5.5, 21, 3.5, 1.2, 
       'Validation Transform\n• Grayscale → RGB\n• Resize (224×224)\n• ImageNet Normalize', 
       color_data, 11)

add_arrow(ax, 3, 21, 3.5, 20)
add_arrow(ax, 7, 21, 6.5, 20)

# 5. MODEL INITIALIZATION
add_box(ax, 2, 19, 6, 1.2, 
       'Load ViT-Base-Patch16-224\nImageNet-21k → ImageNet-1k pretrained\n12 Transformer blocks, 768 hidden dim', 
       color_model, 13)
add_arrow(ax, 5, 19, 5, 18)

# 6. DUAL-HEAD ARCHITECTURE
add_box(ax, 0.5, 16.5, 4.5, 1.5, 
       '4-Class Classifier\nDropout(0.6) → Linear(768→4)\nOutputs: [Benign_calc,\nBenign_mass, Malig_calc, Malig_mass]', 
       color_model, 11, bold=True)

add_box(ax, 5.5, 16.5, 4, 1.5, 
       'Binary Classifier\nDropout(0.6) → Linear(768→2)\nOutputs: [Benign, Malignant]', 
       color_model, 11, bold=True)

add_arrow(ax, 5, 18, 2.75, 18)
add_arrow(ax, 5, 18, 7.5, 18)

# 7. PHASE 1
add_box(ax, 2, 14.5, 6, 1.5, 
       'PHASE 1: Head-Only Training\n30 epochs, LR=5e-5\nFreeze ALL 12 transformer blocks\nTrain: 4-class + binary heads only', 
       color_phase1, 14, bold=True)
add_arrow(ax, 5, 16.5, 5, 14.5)

# 8. LOSS CALCULATION
add_box(ax, 1, 12, 8, 2, 
       'Combined Loss Function\n\n• 60%: FocalLoss(4-class) [γ=2.0, label_smooth=0.1, class_weights]\n• 25%: FocalLoss(binary) [γ=2.0, label_smooth=0.1]\n• 15%: Benign↔Malignant confusion penalty\n\nTotal = 0.6×L_4class + 0.25×L_binary + 0.15×L_confusion', 
       color_loss, 12, bold=True)
add_arrow(ax, 5, 14.5, 5, 14)

# 9. OPTIMIZER & SCHEDULER
add_box(ax, 2, 10.5, 6, 1, 
       'AdamW optimizer + CosineAnnealingLR\nweight_decay=0.08, early_stop=60 epochs', 
       color_phase1, 13)
add_arrow(ax, 5, 12, 5, 11.5)

# 10. PHASE 2
add_box(ax, 2, 9, 6, 1.5, 
       'PHASE 2: Partial Fine-Tuning\n150 epochs, LR=2e-5\nUnfreeze: Last 4 blocks (8,9,10,11) + heads\nDifferential LR: 0.5× for blocks, 1× for heads', 
       color_phase2, 13, bold=True)
add_arrow(ax, 5, 10.5, 5, 10.5)

# 11. TRAINING LOOP
add_box(ax, 0.5, 7, 4, 1.5, 
       'Training Step\n1. Forward: Get CLS token\n2. 4-class output\n3. Binary output\n4. Calculate combined loss\n5. Backprop + update', 
       color_phase2, 11)

add_box(ax, 5, 7, 4.5, 1.5, 
       'Hierarchical Prediction\n1. Binary head → Benign/Malignant\n2. If Benign: argmax(class 0,1)\n3. If Malignant: argmax(class 2,3)\n[MATCHES TRAINING OBJECTIVE]', 
       color_inference, 12, bold=True)

add_arrow(ax, 5, 9, 2.5, 8.5)
add_arrow(ax, 5, 9, 7.25, 8.5)

# 12. EARLY STOPPING
add_box(ax, 2, 5.5, 6, 1, 
       'Early Stopping (Val F1-Score)\nPatience=60, save best model', 
       color_phase2, 13)
add_arrow(ax, 2.5, 7, 3, 6.5)
add_arrow(ax, 7.5, 7, 7, 6.5)

# 13. BEST MODEL
add_box(ax, 2, 4, 6, 1, 
       'Load Best Model\nHighest validation F1-score checkpoint', 
       color_eval, 14, bold=True)
add_arrow(ax, 5, 5.5, 5, 5)

# 14. FINAL EVALUATION
add_box(ax, 0.5, 2, 4, 1.5, 
       'Train Set Evaluation\n• Confusion Matrix\n• ROC Curves (per-class)\n• Precision/Recall/F1\n• AUC scores', 
       color_eval, 11)

add_box(ax, 5, 2, 4.5, 1.5, 
       'Validation Set Evaluation\n• Confusion Matrix\n• ROC Curves (per-class)\n• Precision/Recall/F1\n• AUC scores', 
       color_eval, 11)

add_arrow(ax, 5, 4, 2.5, 3.5)
add_arrow(ax, 5, 4, 7.25, 3.5)

# 15. SAVE OUTPUTS
add_box(ax, 2, 0.5, 6, 1, 
       'Save All Outputs\nModels + Plots + Reports (JSON/CSV/TXT) + History', 
       color_eval, 13)
add_arrow(ax, 2.5, 2, 3.5, 1.5)
add_arrow(ax, 7.5, 2, 6.5, 1.5)

# 16. END
add_box(ax, 3.5, -0.5, 3, 0.8, 'END', color_end, 16, bold=True)
add_arrow(ax, 5, 0.5, 5, 0.3)

# Add legend
legend_y = 27
legend_items = [
    ('Data Processing', color_data),
    ('Model Architecture', color_model),
    ('Phase 1 Training', color_phase1),
    ('Phase 2 Training', color_phase2),
    ('Loss Function', color_loss),
    ('Hierarchical Inference', color_inference),
    ('Evaluation', color_eval)
]

for i, (label, color) in enumerate(legend_items):
    x_pos = 0.3 + (i % 3) * 3
    y_pos = 27.5 - (i // 3) * 0.4
    add_box(ax, x_pos, y_pos, 0.5, 0.25, '', color, 11)
    ax.text(x_pos + 0.7, y_pos + 0.125, label, fontsize=11, va='center')

# Add key innovation callout
ax.add_patch(FancyBboxPatch((9.2, 7), 0.7, 1.5, 
                            boxstyle="round,pad=0.05",
                            edgecolor='red', facecolor='yellow', 
                            linewidth=3, alpha=0.3))
ax.text(9.55, 7.75, '*\nKEY\nINNO-\nVATION', 
       ha='center', va='center', fontsize=13, weight='bold', color='red')

plt.tight_layout()
plt.savefig(r'c:\Documents\Research\Cancer2\VIT_New11_Complete_Pipeline.png', 
           dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print("Complete pipeline flowchart saved!")