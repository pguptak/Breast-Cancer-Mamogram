import json
import numpy as np
from pathlib import Path

versions = ['VIT_New11', 'VIT_New12', 'VIT_New13']

print("="*80)
print("COMPREHENSIVE VIT VERSION COMPARISON")
print("="*80)

for v in versions:
    hist_path = Path(rf'c:\Documents\Research\Cancer2\{v}\reports\training_history.json')
    summary_path = Path(rf'c:\Documents\Research\Cancer2\{v}\reports\summary_report.txt')
    
    if not hist_path.exists():
        print(f"\n{v}: No training history found")
        continue
        
    h = json.load(open(hist_path))
    
    print(f"\n{'='*80}")
    print(f"{v} - Detailed Training Dynamics")
    print(f"{'='*80}")
    
    # Read summary for configuration
    if summary_path.exists():
        try:
            with open(summary_path, encoding='utf-8', errors='ignore') as f:
                lines = f.readlines()
                for line in lines[:15]:
                    if 'Phase' in line or 'Loss:' in line or 'Training completed' in line or 'Best epoch' in line:
                        print(line.strip())
        except:
            pass  # Skip if can't read summary
    
    print(f"\n--- Phase 1 Analysis (Head-only) ---")
    phase1_epochs = 30 if v == 'VIT_New11' else 50
    print(f"Epochs: {phase1_epochs}")
    print(f"Start train acc: {h['train_acc'][0]:.2f}%")
    print(f"End train acc: {h['train_acc'][phase1_epochs-1]:.2f}%")
    print(f"End val acc: {h['val_acc'][phase1_epochs-1]:.2f}%")
    print(f"End val F1: {h['val_f1'][phase1_epochs-1]:.4f}")
    print(f"Gain: {h['train_acc'][phase1_epochs-1] - h['train_acc'][0]:.2f}%")
    
    print(f"\n--- Phase 2 Analysis (Partial fine-tuning) ---")
    print(f"Epochs: {len(h['train_loss']) - phase1_epochs}")
    print(f"Start train acc: {h['train_acc'][phase1_epochs]:.2f}%")
    print(f"Peak train acc: {max(h['train_acc'][phase1_epochs:]):.2f}%")
    print(f"Final train acc: {h['train_acc'][-1]:.2f}%")
    print(f"Peak val acc: {max(h['val_acc'][phase1_epochs:]):.2f}%")
    print(f"Final val acc: {h['val_acc'][-1]:.2f}%")
    print(f"Best F1: {max(h['val_f1']):.4f}")
    
    print(f"\n--- Critical Metrics ---")
    best_epoch = h['val_f1'].index(max(h['val_f1'])) + 1
    print(f"Best epoch: {best_epoch}/{len(h['train_loss'])}")
    print(f"Train acc at best: {h['train_acc'][best_epoch-1]:.2f}%")
    print(f"Val acc at best: {h['val_acc'][best_epoch-1]:.2f}%")
    print(f"Overfitting gap at best: {h['train_acc'][best_epoch-1] - h['val_acc'][best_epoch-1]:.2f}%")
    print(f"Final overfitting gap: {h['train_acc'][-1] - h['val_acc'][-1]:.2f}%")
    
    # Learning rate dynamics
    print(f"\n--- Learning Dynamics ---")
    # Phase 1 learning rate
    train_acc_p1 = h['train_acc'][:phase1_epochs]
    val_acc_p1 = h['val_acc'][:phase1_epochs]
    # Measure learning speed (acc gain per epoch)
    p1_train_speed = (train_acc_p1[-1] - train_acc_p1[0]) / phase1_epochs
    p1_val_speed = (val_acc_p1[-1] - val_acc_p1[0]) / phase1_epochs
    print(f"Phase 1 train learning speed: {p1_train_speed:.3f}% per epoch")
    print(f"Phase 1 val learning speed: {p1_val_speed:.3f}% per epoch")
    
    # Phase 2 learning rate
    train_acc_p2 = h['train_acc'][phase1_epochs:]
    val_acc_p2 = h['val_acc'][phase1_epochs:]
    p2_epochs = len(train_acc_p2)
    p2_train_speed = (train_acc_p2[-1] - train_acc_p2[0]) / p2_epochs if p2_epochs > 0 else 0
    p2_val_speed = (val_acc_p2[-1] - val_acc_p2[0]) / p2_epochs if p2_epochs > 0 else 0
    print(f"Phase 2 train learning speed: {p2_train_speed:.3f}% per epoch")
    print(f"Phase 2 val learning speed: {p2_val_speed:.3f}% per epoch")

print("\n" + "="*80)
print("KEY FINDINGS SUMMARY")
print("="*80)

# Load all for comparison
data = {}
for v in versions:
    hist_path = Path(rf'c:\Documents\Research\Cancer2\{v}\reports\training_history.json')
    if hist_path.exists():
        h = json.load(open(hist_path))
        phase1 = 30 if v == 'VIT_New11' else 50
        data[v] = {
            'phase1_end_train': h['train_acc'][phase1-1],
            'phase1_end_val': h['val_acc'][phase1-1],
            'best_val_acc': max(h['val_acc']),
            'best_val_f1': max(h['val_f1']),
            'final_train': h['train_acc'][-1],
            'final_val': h['val_acc'][-1],
            'overfitting': h['train_acc'][-1] - h['val_acc'][-1]
        }

print("\nPhase 1 Performance (Head-only training):")
for v in versions:
    if v in data:
        print(f"  {v:12s}: Train {data[v]['phase1_end_train']:5.2f}%, Val {data[v]['phase1_end_val']:5.2f}%")

print("\nFinal Best Performance:")
for v in versions:
    if v in data:
        print(f"  {v:12s}: Val Acc {data[v]['best_val_acc']:5.2f}%, F1 {data[v]['best_val_f1']:.4f}, Overfit {data[v]['overfitting']:5.2f}%")

print("\nPerformance vs Overfitting Tradeoff:")
for v in versions:
    if v in data:
        efficiency = data[v]['best_val_acc'] / data[v]['overfitting'] if data[v]['overfitting'] > 0 else 0
        print(f"  {v:12s}: {data[v]['best_val_acc']:.2f}% val / {data[v]['overfitting']:.2f}% overfit = {efficiency:.2f} efficiency")
