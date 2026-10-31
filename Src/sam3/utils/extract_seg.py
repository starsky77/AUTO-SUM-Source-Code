import torch
import os
import jsonlines
from pathlib import Path
from PIL import Image
import numpy as np
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# Configuration — edit these paths before running
merged_file = "/path/to/Cache/YYYYMMDD_HHMMSS/object_descriptions_YYYYMMDD_HHMMSS.jsonl"
images_dir = Path("/path/to/input/images")
output_dir = Path("/path/to/output/segmentation_results/mask")
output_dir.mkdir(parents=True, exist_ok=True)

# Common image extensions to try
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG']

def find_image_by_name(images_dir, image_name):
    """
    Find an image file by name (without extension) in the images directory.
    Returns the full path if found, None otherwise.
    """
    # Remove extension from image_name if present
    base_name = Path(image_name).stem
    
    for ext in IMAGE_EXTENSIONS:
        image_path = images_dir / f"{base_name}{ext}"
        if image_path.exists():
            return image_path
    
    # Also try with original extension from image_name
    image_path = images_dir / image_name
    if image_path.exists():
        return image_path
    
    return None

def sanitize_filename(text):
    """Sanitize text for use in filenames."""
    # Replace spaces and special chars with underscores
    sanitized = text.replace(" ", "_").replace("/", "_").replace("\\", "_")
    sanitized = sanitized.replace(",", "_").replace(".", "_")
    sanitized = sanitized.replace(":", "_").replace(";", "_")
    sanitized = sanitized.replace("(", "_").replace(")", "_")
    sanitized = sanitized.replace("[", "_").replace("]", "_")
    sanitized = sanitized.replace("{", "_").replace("}", "_")
    # Remove multiple consecutive underscores
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    # Remove leading/trailing underscores
    sanitized = sanitized.strip("_")
    return sanitized

# Load the SAM3 model (do this once, it's expensive)
print("Loading SAM3 model...")
model = build_sam3_image_model()
processor = Sam3Processor(model, confidence_threshold=0.4)
print("Model loaded successfully!")

# Read the merged object descriptions file
print(f"\nReading object descriptions from: {merged_file}")
entries = []
with jsonlines.open(merged_file, 'r') as reader:
    for entry in reader:
        entries.append(entry)

print(f"Found {len(entries)} images to process\n")

# Process each image
total_masks = 0
processed_images = 0
skipped_images = 0

for idx, entry in enumerate(entries, 1):
    img_fn = entry.get('img_fn', '')
    img_id = entry.get('img_id', '')
    caption = entry.get('Caption', '')
    caption = caption[0]
    
    if not img_fn:
        print(f"[{idx}/{len(entries)}] Skipping entry {img_id}: No image filename")
        skipped_images += 1
        continue
    
    if not caption or caption.strip().lower() == 'none':
        print(f"[{idx}/{len(entries)}] Skipping {img_fn}: No objects listed")
        skipped_images += 1
        continue
    
    # Find the image file
    image_path = find_image_by_name(images_dir, img_fn)
    if not image_path:
        print(f"[{idx}/{len(entries)}] Skipping {img_fn}: Image file not found")
        skipped_images += 1
        continue
    
    print(f"[{idx}/{len(entries)}] Processing {img_fn}")
    
    try:
        # Load the image
        image = Image.open(image_path)
        inference_state = processor.set_image(image)
        
        # Split caption into individual objects
        objects = [obj.strip() for obj in caption.split(',') if obj.strip()]
        print(f"  Found {len(objects)} objects: {', '.join(objects)}")
        
        # Process each object
        image_masks_count = 0
        for obj_name in objects:
            if not obj_name or obj_name.lower() == 'none':
                continue
            
            try:
                # Get masks for this object
                output = processor.set_text_prompt(state=inference_state, prompt=obj_name)
                masks, boxes, scores = output["masks"], output["boxes"], output["scores"]
                
                if len(masks) == 0:
                    print(f"    No masks found for '{obj_name}'")
                    continue
                
                # Extract original image name (without extension)
                original_image_name = Path(img_fn).stem
                sanitized_obj_name = sanitize_filename(obj_name)
                
                # Save each mask
                for mask_id, mask in enumerate(masks):
                    # Convert mask tensor to numpy array
                    mask_np = mask.squeeze(0).cpu().numpy()
                    # Convert to binary mask (0 or 255)
                    mask_binary = (mask_np > 0.5).astype(np.uint8) * 255
                    # Convert to PIL Image
                    mask_image = Image.fromarray(mask_binary, mode='L')
                    # Create filename: {original_image_name}_{object_name}_mask_{mask_id}.png
                    mask_filename = f"{original_image_name}_{sanitized_obj_name}_mask_{mask_id}.png"
                    mask_path = output_dir / mask_filename
                    # Save the mask
                    mask_image.save(mask_path)
                    image_masks_count += 1
                    total_masks += 1
                
                print(f"    Saved {len(masks)} mask(s) for '{obj_name}'")
                
            except Exception as e:
                print(f"    Error processing object '{obj_name}': {e}")
                continue
        
        processed_images += 1
        print(f"  Total masks saved for this image: {image_masks_count}\n")
        
    except Exception as e:
        print(f"  Error processing image {img_fn}: {e}\n")
        skipped_images += 1
        continue

print(f"\n{'='*60}")
print(f"Processing complete!")
print(f"  Processed images: {processed_images}")
print(f"  Skipped images: {skipped_images}")
print(f"  Total masks saved: {total_masks}")
print(f"  Output directory: {output_dir}")
print(f"{'='*60}")

