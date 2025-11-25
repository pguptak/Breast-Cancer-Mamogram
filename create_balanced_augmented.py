"""
Create a balanced dataset by:
1. Copying all original images
2. Augmenting ONLY the additional images needed to reach 2000 per class
3. Saving augmented images with unique suffixes
"""

import os
import shutil
from pathlib import Path
from PIL import Image
import torchvision.transforms as transforms
import random
from tqdm import tqdm

# Paths
original_dir = Path(r"c:\Documents\Research\Cancer2\Dataset\ORIGINAL_IMAGES")
output_dir = Path(r"c:\Documents\Research\Cancer2\Dataset\Balanced_plus_Augment")

# Target count per class
TARGET_COUNT = 2000

# Augmentation pipeline - applies random rotation from specific angles
def get_augmentation():
    """Returns augmentation with random angle selection"""
    # Randomly choose one angle from [45°, 135°, 315°] or no rotation
    angles = [0, 45, 135, 315]
    chosen_angle = random.choice(angles)
    
    return transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=[chosen_angle, chosen_angle]),  # Fixed angle rotation
    ])

def get_class_counts(directory):
    """Count images in each class folder"""
    counts = {}
    for class_folder in directory.iterdir():
        if class_folder.is_dir():
            image_files = list(class_folder.glob("*.jpg")) + list(class_folder.glob("*.png"))
            counts[class_folder.name] = len(image_files)
    return counts

def copy_original_images(class_name, src_folder, dst_folder):
    """Copy all original images without modification"""
    dst_folder.mkdir(parents=True, exist_ok=True)
    
    image_files = list(src_folder.glob("*.jpg")) + list(src_folder.glob("*.png"))
    
    print(f"\n📁 Copying {len(image_files)} original images from {class_name}...")
    for img_path in tqdm(image_files, desc=f"Copying {class_name}"):
        dst_path = dst_folder / img_path.name
        shutil.copy2(img_path, dst_path)
    
    return len(image_files)

def create_augmented_images(class_name, src_folder, dst_folder, num_needed):
    """Create augmented images for the minority class"""
    image_files = list(src_folder.glob("*.jpg")) + list(src_folder.glob("*.png"))
    
    print(f"\n🔄 Creating {num_needed} augmented images for {class_name}...")
    
    augmented_count = 0
    while augmented_count < num_needed:
        # Randomly select an image
        img_path = random.choice(image_files)
        
        # Load and augment with random angle
        img = Image.open(img_path).convert('RGB')
        augmentation = get_augmentation()  # Get fresh augmentation with random angle
        img_augmented = augmentation(img)
        
        # Save with unique suffix
        base_name = img_path.stem
        ext = img_path.suffix
        aug_name = f"{base_name}_aug{augmented_count:04d}{ext}"
        aug_path = dst_folder / aug_name
        
        img_augmented.save(aug_path, quality=95)
        augmented_count += 1
        
        if augmented_count % 100 == 0:
            print(f"  ✓ Created {augmented_count}/{num_needed} augmented images")
    
    return augmented_count

def main():
    print("=" * 80)
    print("CREATING BALANCED DATASET WITH AUGMENTATION")
    print("=" * 80)
    
    # Get current class distribution
    class_counts = get_class_counts(original_dir)
    
    print("\n📊 Original Distribution:")
    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count} images")
    
    print(f"\n🎯 Target: {TARGET_COUNT} images per class")
    print(f"📂 Output: {output_dir}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each class
    total_original = 0
    total_augmented = 0
    
    for class_name, original_count in sorted(class_counts.items()):
        src_folder = original_dir / class_name
        dst_folder = output_dir / class_name
        
        print(f"\n{'=' * 60}")
        print(f"Processing: {class_name}")
        print(f"{'=' * 60}")
        
        # Step 1: Copy all original images
        copied = copy_original_images(class_name, src_folder, dst_folder)
        total_original += copied
        
        # Step 2: Create augmented images if needed
        num_needed = TARGET_COUNT - original_count
        if num_needed > 0:
            augmented = create_augmented_images(class_name, src_folder, dst_folder, num_needed)
            total_augmented += augmented
            print(f"  ✓ Added {augmented} augmented images")
        else:
            print(f"  ✓ Class already has {original_count} images (no augmentation needed)")
        
        # Verify final count
        final_count = len(list(dst_folder.glob("*.jpg")) + list(dst_folder.glob("*.png")))
        print(f"  📊 Final count: {final_count} images")
        
        if final_count != TARGET_COUNT:
            print(f"  ⚠️  WARNING: Expected {TARGET_COUNT}, got {final_count}")
    
    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"✅ Total original images: {total_original}")
    print(f"✅ Total augmented images: {total_augmented}")
    print(f"✅ Total images: {total_original + total_augmented}")
    print(f"✅ Classes: {len(class_counts)}")
    print(f"✅ Images per class: {TARGET_COUNT}")
    print(f"✅ Output directory: {output_dir}")
    
    # Verify final distribution
    print("\n📊 Final Distribution:")
    final_counts = get_class_counts(output_dir)
    for class_name, count in sorted(final_counts.items()):
        original = class_counts[class_name]
        augmented = count - original
        print(f"  {class_name}: {count} total ({original} original + {augmented} augmented)")
    
    print("\n✅ Balanced dataset created successfully!")
    print(f"📁 Location: {output_dir}")
    print("\n💡 Next: Update train_vit_balanced_partial.py to use this folder:")
    print(f'   data_dir = Path(r"{output_dir}")')

if __name__ == "__main__":
    # Set random seed for reproducibility
    random.seed(42)
    main()
