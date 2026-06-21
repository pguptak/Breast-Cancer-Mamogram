import json

h = json.load(open(r'c:\Documents\Research\Cancer2\VIT_New13\reports\training_history.json'))
print(f"Total epochs: {len(h['train_loss'])}")
print(f"Best val acc: {max(h['val_acc']):.2f}% at epoch {h['val_acc'].index(max(h['val_acc']))+1}")
print(f"Best val F1: {max(h['val_f1']):.4f} at epoch {h['val_f1'].index(max(h['val_f1']))+1}")
print(f"Final train acc: {h['train_acc'][-1]:.2f}%")
print(f"Final val acc: {h['val_acc'][-1]:.2f}%")
print(f"Phase 1 best val acc: {max(h['val_acc'][:50]):.2f}% at epoch {h['val_acc'][:50].index(max(h['val_acc'][:50]))+1}")
print(f"Phase 2 best val acc: {max(h['val_acc'][50:]):.2f}% at epoch {h['val_acc'][50:].index(max(h['val_acc'][50:]))+51}")
print(f"Min val loss: {min(h['val_loss']):.4f} at epoch {h['val_loss'].index(min(h['val_loss']))+1}")
print(f"Phase 1 end train acc: {h['train_acc'][49]:.2f}%")
print(f"Phase 2 end train acc: {h['train_acc'][-1]:.2f}%")
print(f"Overfitting gap: {h['train_acc'][-1] - h['val_acc'][-1]:.2f}%")

# Confusion matrix analysis
cm = [[278,50,52,21],[48,264,31,57],[87,32,232,49],[21,75,52,252]]
benign_as_malignant = cm[0][2]+cm[0][3]+cm[1][2]+cm[1][3]
malignant_as_benign = cm[2][0]+cm[2][1]+cm[3][0]+cm[3][1]
total_bm_errors = benign_as_malignant + malignant_as_benign
print(f"\nBenign->Malignant errors: {benign_as_malignant}")
print(f"Malignant->Benign errors: {malignant_as_benign}")
print(f"Total benign<->malignant errors: {total_bm_errors}")
