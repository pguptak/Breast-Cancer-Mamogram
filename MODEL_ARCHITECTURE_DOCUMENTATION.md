# Vision Transformer (ViT) Model Architecture and Training Configuration

## **1. EXACT MODEL ARCHITECTURE SPECIFICATION**

### **1.1 Base Model**
- **Architecture**: Vision Transformer Base (ViT-Base-Patch16-224)
- **Pretrained Weights**: Google's ViT-Base-Patch16-224 (ImageNet-21k pretraining → ImageNet-1k fine-tuning)
- **Source**: `google/vit-base-patch16-224` from Hugging Face Transformers

### **1.2 Input Specifications**
- **Input Image Size**: 224 × 224 pixels (RGB)
- **Patch Size**: 16 × 16 pixels
- **Number of Patches**: (224 / 16)² = 196 patches
- **Channels**: 3 (RGB)

### **1.3 Architecture Details**
- **Number of Transformer Blocks (Depth)**: 12 layers
- **Hidden Dimension (Embedding Dimension)**: 768
- **Number of Attention Heads**: 12 heads per layer
- **MLP Hidden Dimension**: 3072 (4 × hidden_size)
- **Attention Head Dimension**: 768 / 12 = 64
- **Total Parameters**: ~86 million

### **1.4 Positional Encoding**
- **Type**: Learnable 1D positional embeddings
- **Dimensions**: 197 × 768 (196 patches + 1 CLS token)

### **1.5 Classification Head (Modified)**
The original classification head is replaced with:
```
Classifier:
  - Dropout (p=0.5)
  - Linear (768 → 4)
```
- **Input**: Hidden state of CLS token (768 dimensions)
- **Dropout Rate**: 0.5 (for regularization)
- **Output Classes**: 4 (Benign_calcified, Benign_mass, Malignant_calcified, Malignant_mass)

### **1.6 Pretraining Details**
- **Stage 1**: Pretrained on ImageNet-21k (14M images, 21,841 classes)
- **Stage 2**: Fine-tuned on ImageNet-1k (1.2M images, 1,000 classes)
- **Stage 3**: Our fine-tuning on mammogram classification (4 classes)

---

## **2. LOSS FUNCTION SPECIFICATION**

### **2.1 Primary Loss Function: Weighted Cross-Entropy with Label Smoothing**
```python
criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
```

#### **Components:**
1. **Cross-Entropy Loss**: Standard categorical cross-entropy for multi-class classification
   - Formula: L = -Σ y_i * log(ŷ_i)
   
2. **Class Weights**: Inverse frequency weighting to handle class imbalance
   - Computed as: weight_i = total_samples / (num_classes × class_i_samples)
   
3. **Label Smoothing**: ε = 0.1
   - Prevents overconfidence by smoothing target distribution
   - New target: y'_i = (1 - ε) * y_i + ε / num_classes

### **2.2 MSE Clarification**
**IMPORTANT**: Mean Squared Error (MSE) is **NOT** used as the loss function for training.

- **Training Loss**: Cross-Entropy (as specified above)
- **MSE Usage**: If MSE appears anywhere in code/results, it is for **monitoring purposes only** or was used in preliminary experiments
- **Justification**: Cross-entropy is the standard and appropriate loss for multi-class classification tasks

---

## **3. TRAINING HYPERPARAMETERS**

### **3.1 Two-Phase Training Strategy**

#### **Phase 1: Head-Only Training (Frozen Backbone)**
- **Duration**: 30 epochs
- **Frozen Layers**: All 12 transformer blocks
- **Trainable Layers**: Classification head only (~3K parameters)
- **Learning Rate**: 5e-5
- **Purpose**: Initialize classification head while preserving pretrained features

#### **Phase 2: Partial Fine-Tuning**
- **Duration**: 20 epochs  
- **Frozen Layers**: First 8 transformer blocks (0-7)
- **Trainable Layers**: Last 4 transformer blocks (8-11) + classification head (~33M parameters)
- **Learning Rate**: 2e-5
- **Purpose**: Adapt higher-level features to mammogram domain

### **3.2 Optimizer Configuration**
- **Optimizer**: AdamW
- **Weight Decay**: 0.5
- **Betas**: (0.9, 0.999) [default]
- **Epsilon**: 1e-8 [default]

### **3.3 Batch Configuration**
- **Batch Size**: 16
- **Gradient Accumulation**: None
- **Mixed Precision Training**: Enabled (AMP - Automatic Mixed Precision)

### **3.4 Learning Rate Scheduling**
- **Scheduler**: CosineAnnealingLR
- **T_max Phase 1**: 30 epochs
- **T_max Phase 2**: 20 epochs
- **Minimum LR**: Cosine decay to near-zero

### **3.5 Regularization Techniques**
1. **Dropout**: 0.5 in classification head
2. **Weight Decay**: 0.5 (L2 regularization)
3. **Label Smoothing**: 0.1
4. **Data Augmentation**: (see Section 3.6)

### **3.6 Data Augmentation (Training Set Only)**
Applied transformations:
1. **Resize**: 224 × 224
2. **RandomResizedCrop**: Scale (0.8, 1.0)
3. **RandomHorizontalFlip**: p = 0.5
4. **RandomRotation**: ±10 degrees
5. **ToTensor**: Conversion to tensor
6. **Normalization**: mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]

**Validation/Test Set**: Only Resize → ToTensor → Normalization (no augmentation)

### **3.7 Early Stopping**
- **Metric**: Validation F1-Score (weighted)
- **Patience**: 66 epochs
- **Mode**: Maximize F1-Score

### **3.8 Data Split**
- **Training Set**: 95% of total data
- **Validation Set**: 5% of total data
- **Test Set**: Separate holdout (not used in training)
- **Stratification**: Yes (maintains class distribution)

### **3.9 Computational Configuration**
- **Device**: CUDA GPU (if available)
- **Mixed Precision**: Enabled (FP16/FP32)
- **Num Workers**: 4 (data loading)
- **Pin Memory**: Enabled
- **Prefetch Factor**: 2
- **cuDNN Benchmark**: Enabled

### **3.10 Reproducibility**
- **Random Seed**: 42 (PyTorch, NumPy)
- **Deterministic Operations**: Enabled where possible

---

## **4. DATA PREPROCESSING**

### **4.1 Input Pipeline**
1. Load grayscale/RGB mammogram images
2. Convert to RGB (3 channels) if needed
3. Apply data augmentation (training only)
4. Resize to 224 × 224
5. Normalize with mean=0.5, std=0.5 per channel

### **4.2 Class Distribution & Weights**
The model handles class imbalance using inverse frequency weighting:
- **Class weights** are computed per training batch
- Applied in CrossEntropyLoss
- Prevents bias toward majority classes

---

## **5. EVALUATION METRICS**

### **5.1 Primary Metrics**
- **Accuracy**: Overall classification accuracy
- **Weighted F1-Score**: F1 weighted by class support (primary metric for model selection)
- **Macro F1-Score**: Unweighted average F1 across classes

### **5.2 Per-Class Metrics**
- **Precision**: Per class
- **Recall**: Per class  
- **F1-Score**: Per class
- **Support**: Number of samples per class

### **5.3 Confusion Matrix**
- 4 × 4 matrix showing true vs predicted labels
- Saved as heatmap visualization

---

## **6. MODEL SAVING & CHECKPOINTING**

- **Best Model Selection**: Based on highest validation F1-Score
- **Checkpoint Contains**:
  - Model state dictionary
  - Optimizer state dictionary
  - Epoch number
  - Validation F1-Score

---

## **7. TECHNICAL IMPLEMENTATION NOTES**

### **7.1 Why Two-Phase Training?**
1. **Stability**: Prevents catastrophic forgetting of pretrained features
2. **Efficiency**: Faster initial convergence with frozen backbone
3. **Performance**: Better final performance than full fine-tuning or pure transfer learning

### **7.2 Why Last 4 Blocks?**
- **Higher-level features**: Last blocks capture task-specific patterns
- **Lower-level preservation**: Early blocks retain general visual features from ImageNet
- **Computational efficiency**: Reduces trainable parameters vs full fine-tuning

### **7.3 Mixed Precision Training Benefits**
- **Speed**: ~2× faster training
- **Memory**: Reduced GPU memory usage
- **Accuracy**: Negligible impact with AMP's automatic scaling

---

## **8. REPRODUCIBILITY CHECKLIST**

To reproduce this work, ensure:
- ✅ Exact model: `google/vit-base-patch16-224`
- ✅ Input size: 224 × 224 × 3
- ✅ Patch size: 16 × 16
- ✅ Batch size: 16
- ✅ Learning rates: Phase 1 (5e-5), Phase 2 (2e-5)
- ✅ Optimizer: AdamW with weight decay 0.5
- ✅ Loss: CrossEntropyLoss with class weights & label smoothing 0.1
- ✅ Scheduler: CosineAnnealingLR
- ✅ Dropout: 0.5 in classifier
- ✅ Data augmentation: RandomResizedCrop, HFlip, Rotation
- ✅ Random seed: 42
- ✅ Two-phase strategy: 30 epochs (head) + 20 epochs (last 4 blocks)

---

## **9. REFERENCES**

1. Dosovitskiy, A., et al. (2021). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." ICLR 2021.
2. Google Research ViT Models: https://github.com/google-research/vision_transformer
3. Hugging Face Transformers: https://huggingface.co/google/vit-base-patch16-224

---

**Document Version**: 1.0  
**Last Updated**: January 5, 2026  
**Contact**: Research Team - Cancer Classification Project
