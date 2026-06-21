import re
from pathlib import Path
import shutil

# Paths
overlay_base = Path(r"c:\Documents\Research\Cancer2\HEATMAP_TEST\Overlay")
archive_base = Path(r"c:\Documents\Research\Cancer2\archive (1)\jpeg")
dest_base = Path(r"c:\Documents\Research\Cancer2\Test_IMAGES")

categories = ["Benign_calcified", "Benign_mass", "Malignant_calcified", "Malignant_mass"]

print("Copying images from overlay references...")

total_copied = 0

for category in categories:
    print(f"\n{category}:")
    overlay_folder = overlay_base / category
    dest_folder = dest_base / category
    dest_folder.mkdir(parents=True, exist_ok=True)
    
    copied = 0
    
    for overlay_file in overlay_folder.glob("*_overlay.png"):
        # Parse: 1.3.6.1.4.1.9590.100.1.2.XXXXX_1-126.jpg_0873_overlay.png
        # Extract: DICOM_ID and image_name
        match = re.match(r'^(1\.3\.6\.1\.4\.1\.9590\.100\.1\.2\.\d+)_(1-\d+\.jpg)_\d+_overlay\.png$', overlay_file.name)
        
        if match:
            dicom_id = match.group(1)
            image_name = match.group(2)
            
            # Find image in archive
            source = archive_base / dicom_id / image_name
            
            if source.exists():
                # Copy with overlay filename (without _overlay.png)
                overlay_base_name = overlay_file.stem.replace('_overlay', '')
                dest = dest_folder / f"{overlay_base_name}.jpg"
                
                shutil.copy2(source, dest)
                copied += 1
    
    print(f"  Copied {copied} images")
    total_copied += copied

print(f"\nTotal copied: {total_copied}")

# Count final
print("\nFinal counts:")
grand_total = 0
for category in categories:
    dest_folder = dest_base / category
    count = len(list(dest_folder.glob("*.jpg")))
    print(f"  {category}: {count}")
    grand_total += count

print(f"  TOTAL: {grand_total}")
