import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

fig, ax = plt.subplots(figsize=(22, 18))
ax.set_xlim(0, 20)
ax.set_ylim(-1.5, 14.5)
ax.axis('off')

# Color scheme
color_phase2 = '#E91E63'      # Pink
color_loss = '#FFC107'         # Amber
color_inference = '#F44336'    # Red
color_forward = '#9C27B0'      # Purple
color_backward = '#FF9800'     # Orange
color_freeze = '#B0BEC5'       # Gray
color_unfreeze = '#4CAF50'     # Green
color_decision = '#00BCD4'     # Cyan

def add_box(ax, x, y, w, h, text, color, text_size=11, bold=False, edge_width=2):
    """Add a rounded box with text"""
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15", 
                         edgecolor='black', facecolor=color, linewidth=edge_width)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
           fontsize=text_size, weight=weight, wrap=True)

def add_arrow(ax, x1, y1, x2, y2, label='', style='->', width=2, color='black'):
    """Add arrow between boxes"""
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                           arrowstyle=style, mutation_scale=25,
                           linewidth=width, color=color)
    ax.add_patch(arrow)
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mid_x + 0.3, mid_y, label, fontsize=10, 
               bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='black'))

def add_diamond(ax, x, y, w, h, text, color, text_size=11):
    """Add a decision diamond"""
    points = np.array([[x+w/2, y+h], [x+w, y+h/2], [x+w/2, y], [x, y+h/2]])
    diamond = mpatches.Polygon(points, closed=True, edgecolor='black', 
                              facecolor=color, linewidth=2)
    ax.add_patch(diamond)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', 
           fontsize=text_size, weight='bold', wrap=True)

# Title
ax.text(10, 14.0, 'Phase 2: Detailed Training Flow with Hierarchical Inference', 
       ha='center', fontsize=22, weight='bold')
ax.text(10, 13.3, 'Focus: Last 4 Blocks + Dual-Head + Triple Loss + Hierarchical Prediction', 
       ha='center', fontsize=14, style='italic')

# ============================================================
# SECTION 1: PHASE 2 ARCHITECTURE (LEFT)
# ============================================================
ax.text(5, 11.5, 'SECTION 1: Phase 2 Architecture', ha='center', fontsize=16, weight='bold', 
       bbox=dict(boxstyle='round', facecolor='#E3F2FD', edgecolor='black', linewidth=2, pad=0.3))

# Input image
add_box(ax, 3.5, 10.0, 3, 0.8, 'Input Image\n224x224', color_forward, 12, bold=True)
add_arrow(ax, 5, 10.0, 5, 9.3)

# ViT Blocks 0-7 (Frozen)
add_box(ax, 3, 8.2, 4, 1.1, 'ViT Blocks 0-7\n[FROZEN]\nNo gradient flow', color_freeze, 12, bold=True)
add_arrow(ax, 5, 9.3, 5, 9.3)

# ViT Blocks 8-11 (Unfrozen)
add_box(ax, 3, 6.7, 4, 1.0, 'ViT Blocks 8-11\n[TRAINABLE]\nLower learning rate', color_unfreeze, 11, bold=True, edge_width=3)
add_arrow(ax, 5, 8.2, 5, 7.7)

# CLS Token extraction
add_box(ax, 3.5, 5.7, 3, 0.7, 'Extract CLS Token\n(Global features)', color_forward, 11)
add_arrow(ax, 5, 6.7, 5, 6.4)

# Dual heads
add_box(ax, 1, 4.5, 3, 1.0, '4-Class Head\n4 outputs\n(Benign/Malignant\nx Calcified/Mass)', color_unfreeze, 10, bold=True, edge_width=3)

add_box(ax, 6, 4.5, 3, 1.0, 'Binary Head\n2 outputs\n(Benign vs\nMalignant)', color_unfreeze, 10, bold=True, edge_width=3)

add_arrow(ax, 4.5, 6.0, 2.5, 5.5)
add_arrow(ax, 5.5, 6.0, 7.5, 5.5)

# Forward arrows to loss section
add_arrow(ax, 2.5, 4.5, 2.5, 4.3, color='purple', width=3)
add_arrow(ax, 7.5, 4.5, 7.5, 4.3, color='purple', width=3)

# ============================================================
# SECTION 2: LOSS COMPUTATION (CENTER)
# ============================================================
ax.text(5, 4.0, 'SECTION 2: Triple Loss Calculation', ha='center', fontsize=15, weight='bold',
       bbox=dict(boxstyle='round', facecolor='#FFF9C4', edgecolor='black', linewidth=2, pad=0.4))

# 4-class loss
add_box(ax, 0.5, 2.5, 4, 0.8, 'FocalLoss (4-class)\nWeight: 60%', color_loss, 11, bold=True)

# Binary loss
add_box(ax, 5.5, 2.5, 4, 0.8, 'FocalLoss (binary)\nWeight: 25%', color_loss, 11, bold=True)

# Confusion penalty
add_box(ax, 10.5, 2.5, 4, 0.8, 'Confusion Penalty\nWeight: 15%', color_loss, 11, bold=True)

# Arrows from heads to losses
add_arrow(ax, 2.5, 3.6, 2.5, 3.8, color='purple', width=2)
add_arrow(ax, 7.5, 3.6, 7.5, 3.8, color='purple', width=2)
add_arrow(ax, 2.5, 3.6, 12.5, 3.8, color='purple', width=2)

# Combined loss
add_box(ax, 3.5, 0.9, 8, 0.9, 'Combined Loss (60% + 25% + 15%)\nUpdate blocks 8-11 + both heads', color_backward, 11, bold=True)

add_arrow(ax, 2.5, 2.5, 5, 1.8)
add_arrow(ax, 7.5, 2.5, 7.5, 1.8)
add_arrow(ax, 12.5, 2.5, 10, 1.8)

# ============================================================
# SECTION 3: HIERARCHICAL INFERENCE (RIGHT)
# ============================================================
ax.text(15.5, 11.5, 'SECTION 3: Hierarchical Inference', ha='center', fontsize=16, weight='bold',
       bbox=dict(boxstyle='round', facecolor='#FFEBEE', edgecolor='black', linewidth=2, pad=0.3))

# Start inference
add_box(ax, 13.5, 10.0, 4, 0.8, 'Forward Pass Complete\nGet outputs from both heads', color_inference, 12, bold=True)
add_arrow(ax, 15.5, 10.0, 15.5, 9.5)

# Step 1: Binary decision
add_box(ax, 13.5, 8.8, 4, 0.7, 'STEP 1: Binary Classifier\nDecide: Benign or Malignant?', color_decision, 11, bold=True)
add_arrow(ax, 15.5, 9.5, 15.5, 9.5)

# Decision diamond
add_diamond(ax, 14.5, 7.4, 2, 1.1, 'Benign\nor\nMalignant?', color_decision, 12)
add_arrow(ax, 15.5, 8.8, 15.5, 8.5)

# Benign branch
add_box(ax, 11, 6.1, 3.5, 1.1, 'BENIGN Branch\nChoose between:\n• Benign_calcified\n• Benign_mass', '#A5D6A7', 11, bold=True)
add_arrow(ax, 14.5, 7.95, 13, 7.2, 'YES', width=3, color='green')

# Malignant branch
add_box(ax, 16, 6.1, 3.5, 1.1, 'MALIGNANT Branch\nChoose between:\n• Malignant_calcified\n• Malignant_mass', '#EF9A9A', 11, bold=True)
add_arrow(ax, 16.5, 7.95, 18, 7.2, 'NO', width=3, color='red')

# Final predictions
add_box(ax, 11, 4.7, 3.5, 0.7, 'Output: 0 or 1\n(Benign subtype)', '#66BB6A', 11, bold=True)
add_arrow(ax, 12.75, 6.1, 12.75, 5.4)

add_box(ax, 16, 4.7, 3.5, 0.7, 'Output: 2 or 3\n(Malignant subtype)', '#E57373', 11, bold=True)
add_arrow(ax, 17.75, 6.1, 17.75, 5.4)

# Merge predictions
add_box(ax, 13.5, 3.3, 4, 0.9, 'Final Prediction\n(0, 1, 2, or 3)\nMatches training hierarchy!', color_inference, 12, bold=True, edge_width=4)
add_arrow(ax, 12.75, 4.7, 14.5, 4.2)
add_arrow(ax, 17.75, 4.7, 16.5, 4.2)

# Key innovation box
add_box(ax, 12, 1.5, 7, 1.1, '*** KEY INNOVATION ***\n\nBinary head USED during prediction\nMatches training objective\nBreaks the 73-76% plateau!', '#FFD700', 12, bold=True, edge_width=5)
add_arrow(ax, 15.5, 3.3, 15.5, 2.6)

# ============================================================
# COMPARISON BOX
# ============================================================
add_box(ax, 0.5, -0.5, 5.5, 0.6, 'X OLD: Pick all 4 at once', '#FFCDD2', 11, bold=True)
add_box(ax, 7, -0.5, 5.5, 0.6, '> NEW: Binary then subtype', '#C8E6C9', 11, bold=True)

# Add connecting flow
add_arrow(ax, 12, -0.2, 13.5, 1.9, '', width=2, color='orange')

# Legend
legend_items = [
    ('Frozen Blocks', color_freeze),
    ('Trainable Blocks/Heads', color_unfreeze),
    ('Loss Components', color_loss),
    ('Hierarchical Inference', color_inference),
    ('Decision Point', color_decision),
]

for i, (label, color) in enumerate(legend_items):
    x_pos = 0.5 + i * 3.9
    add_box(ax, x_pos, 12.3, 0.6, 0.3, '', color, 10)
    ax.text(x_pos + 0.8, 12.45, label, fontsize=11, va='center', weight='bold')

plt.tight_layout()
plt.savefig(r'c:\Documents\Research\Cancer2\VIT_New11_Detailed_Phase2_Loss_Inference.png', 
           dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print("Detailed Phase 2 + Loss + Hierarchical Inference flowchart saved!")
