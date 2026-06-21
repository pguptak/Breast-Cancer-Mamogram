import shutil
from pathlib import Path
import random

# Paths
original_dir = Path(r"c:\Documents\Research\Cancer2\ORIGINAL_IMAGES")
balanced_dir = Path(r"c:\Documents\Research\Cancer2\Balanced")

categories = ["Benign_calcified", "Benign_mass", "Malignant_calcified", "Malignant_mass"]
target_count = 2000

print("UPSAMPLING ALL CLASSES TO 2000 IMAGES")
print("=" * 60)

for category in categories:
    print(f"\n{category}:")
    
    source_folder = original_dir / category
    dest_folder = balanced_dir / category
    dest_folder.mkdir(parents=True, exist_ok=True)
    
    # Get all source images
    source_images = list(source_folder.glob("*.jpg"))
    current_count = len(source_images)
    
    print(f"  Original images: {current_count}")
    print(f"  Target: {target_count}")
    
    if current_count == 0:
        print(f"  ⚠️  No images found in source folder")
        continue
    
    # Clear destination folder
    for file in dest_folder.glob("*.jpg"):
        file.unlink()
    
    # Copy all original images first
    for i, img in enumerate(source_images):
        dest_file = dest_folder / img.name
        shutil.copy2(img, dest_file)
    
    copied = current_count
    
    # Upsample if needed
    if current_count < target_count:
        needed = target_count - current_count
        print(f"  Upsampling: need {needed} more images")
        
        # Repeat images to reach target
        for i in range(needed):
            # Pick random image from source
            source_img = random.choice(source_images)
            
            # Create unique filename
            dest_file = dest_folder / f"{source_img.stem}_dup{i+1}.jpg"
            shutil.copy2(source_img, dest_file)
            copied += 1
    
    final_count = len(list(dest_folder.glob("*.jpg")))
    print(f"  ✅ Final count: {final_count}")

print("\n" + "=" * 60)
print("FINAL BALANCED DATASET:")
print("=" * 60)

total = 0
for category in categories:
    dest_folder = balanced_dir / category
    count = len(list(dest_folder.glob("*.jpg")))
    total += count
    print(f"{category:25}: {count:4} images")

print("-" * 60)
print(f"{'TOTAL':25}: {total:4} images")
print("=" * 60)
print(f"\n✅ All classes balanced to {target_count} images each!")
