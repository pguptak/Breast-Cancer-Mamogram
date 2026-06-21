"""
Create a balanced mammogram dataset by:
1. Copying all original images
2. Augmenting ONLY the additional images needed to reach TARGET_COUNT per class
3. Using medically safe augmentations suitable for all 4 classes
"""

import os
import shutil
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
import random
from tqdm import tqdm

# =========================
# PATHS
# =========================
original_dir = Path(r"c:\Documents\Research\Cancer2\Dataset\OG2")
output_dir = Path(r"c:\Documents\Research\Cancer2\Dataset\Balanced_plus_Augment2")

# Target images per class
TARGET_COUNT = 2000

# =========================
# SAFE AUGMENTATION PIPELINE
# =========================
def get_augmentation():
    """
    Medically safe augmentation for mammograms
    Works for:
    - Benign / Malignant
    - Mass / Calcified
    """
    return transforms.Compose([
        # Mild zoom & crop (preserves lesions)
        transforms.RandomResizedCrop(
            size=224,
            scale=(0.85, 1.0),
            ratio=(0.95, 1.05)
        ),

        # Horizontal flip (left/right breast symmetry)
        transforms.RandomHorizontalFlip(p=0.5),

        # Small rotation only (realistic acquisition variation)
        transforms.RandomRotation(degrees=10),

        # Mild intensity variation (important for calcifications)
        transforms.ColorJitter(
            brightness=0.1,
            contrast=0.15
        ),
    ])

# =========================
# UTILITIES
# =========================
def get_class_counts(directory):
    """Count images in each class folder"""
    counts = {}
    for class_folder in directory.iterdir():
        if class_folder.is_dir():
            images = list(class_folder.glob("*.jpg")) + list(class_folder.glob("*.png"))
            counts[class_folder.name] = len(images)
    return counts

def copy_original_images(class_name, src_folder, dst_folder):
    """Copy original images without modification"""
    dst_folder.mkdir(parents=True, exist_ok=True)
    image_files = list(src_folder.glob("*.jpg")) + list(src_folder.glob("*.png"))

    print(f"\n📁 Copying {len(image_files)} original images for {class_name}")
    for img_path in tqdm(image_files, desc=f"Copying {class_name}"):
        shutil.copy2(img_path, dst_folder / img_path.name)

    return len(image_files)

def create_augmented_images(class_name, src_folder, dst_folder, num_needed):
    """Create augmented images to balance the class"""
    image_files = list(src_folder.glob("*.jpg")) + list(src_folder.glob("*.png"))

    print(f"\n🔄 Creating {num_needed} augmented images for {class_name}")
    aug_count = 0

    while aug_count < num_needed:
        img_path = random.choice(image_files)
        img = Image.open(img_path).convert("RGB")

        augmentation = get_augmentation()
        img_aug = augmentation(img)

        base = img_path.stem
        ext = img_path.suffix
        aug_name = f"{base}_aug_{aug_count:04d}{ext}"

        img_aug.save(dst_folder / aug_name, quality=95)
        aug_count += 1

        if aug_count % 100 == 0:
            print(f"  ✓ {aug_count}/{num_needed} created")

    return aug_count

# =========================
# MAIN
# =========================
def main():
    print("=" * 80)
    print("CREATING BALANCED MAMMOGRAM DATASET (SAFE AUGMENTATION)")
    print("=" * 80)

    class_counts = get_class_counts(original_dir)

    print("\n📊 Original Distribution:")
    for cls, cnt in sorted(class_counts.items()):
        print(f"  {cls}: {cnt}")

    print(f"\n🎯 Target per class: {TARGET_COUNT}")
    print(f"📂 Output directory: {output_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    total_original = 0
    total_augmented = 0

    for class_name, original_count in sorted(class_counts.items()):
        print("\n" + "=" * 60)
        print(f"Processing class: {class_name}")
        print("=" * 60)

        src = original_dir / class_name
        dst = output_dir / class_name

        copied = copy_original_images(class_name, src, dst)
        total_original += copied

        needed = TARGET_COUNT - original_count
        if needed > 0:
            augmented = create_augmented_images(class_name, src, dst, needed)
            total_augmented += augmented
            print(f"  ✓ Added {augmented} augmented images")
        else:
            print("  ✓ No augmentation needed")

        final_count = len(list(dst.glob("*.jpg")) + list(dst.glob("*.png")))
        print(f"  📊 Final count: {final_count}")

        if final_count != TARGET_COUNT:
            print(f"  ⚠️ WARNING: Expected {TARGET_COUNT}, got {final_count}")

    # =========================
    # SUMMARY
    # =========================
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Original images: {total_original}")
    print(f"Augmented images: {total_augmented}")
    print(f"Total images: {total_original + total_augmented}")
    print(f"Classes: {len(class_counts)}")
    print(f"Images per class: {TARGET_COUNT}")
    print(f"Dataset location: {output_dir}")

    print("\n📊 Final Distribution:")
    final_counts = get_class_counts(output_dir)
    for cls, cnt in sorted(final_counts.items()):
        print(f"  {cls}: {cnt}")

    print("\n✅ Balanced dataset created successfully!")
    print("\n➡️ Update training script:")
    print(f'   data_dir = Path(r"{output_dir}")')

# =========================
# ENTRY POINT
# =========================
if __name__ == "__main__":
    random.seed(42)
    main()
