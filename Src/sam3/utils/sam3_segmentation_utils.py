"""
SAM3-based segmentation: process JSONL object descriptions and produce masks.
Replaces GroundingDINO+SAM with SAM3 (text-prompted segmentation).
"""
import os
import sys
import json
from pathlib import Path
import numpy as np
from PIL import Image

# Ensure sam3 repo root (parent of utils/) is on path so "from sam3.xxx" resolves
_this_dir = os.path.dirname(os.path.abspath(__file__))
_sam3_root = os.path.dirname(_this_dir)
if _sam3_root not in sys.path:
    sys.path.insert(0, _sam3_root)

# Common image extensions to try
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.JPG', '.JPEG', '.png', '.PNG']


def find_image_by_name(images_base_path, image_name):
    """
    Find an image file by name (without extension) in the images directory.
    Returns the full path if found, None otherwise.
    """
    base_path = Path(images_base_path)
    base_name = Path(image_name).stem

    for ext in IMAGE_EXTENSIONS:
        image_path = base_path / f"{base_name}{ext}"
        if image_path.exists():
            return str(image_path)

    image_path = base_path / image_name
    if image_path.exists():
        return str(image_path)

    return None


def sanitize_filename(text):
    """Sanitize text for use in filenames."""
    sanitized = text.replace(" ", "_").replace("/", "_").replace("\\", "_")
    sanitized = sanitized.replace(",", "_").replace(".", "_")
    sanitized = sanitized.replace(":", "_").replace(";", "_")
    sanitized = sanitized.replace("(", "_").replace(")", "_")
    sanitized = sanitized.replace("[", "_").replace("]", "_")
    sanitized = sanitized.replace("{", "_").replace("}", "_")
    while "__" in sanitized:
        sanitized = sanitized.replace("__", "_")
    sanitized = sanitized.strip("_")
    return sanitized


def process_json_to_segmentation(
    json_file_path,
    image_base_path,
    output_dir,
    confidence_threshold=0.4,
    cuda_device=0,
):
    """
    Process JSONL file containing image descriptions using SAM3 text-prompted segmentation.
    Saves binary masks under output_dir/mask with naming: {image_stem}_{object_name}_mask_{id}.png.

    Args:
        json_file_path (str): Path to the JSONL file (img_id, img_fn, Caption list per line).
        image_base_path (str): Base path where images are stored.
        output_dir (str): Directory to save outputs (mask subdir will be created).
        confidence_threshold (float): SAM3 confidence threshold (default 0.4).
        cuda_device (int): CUDA device index (default 0).

    Returns:
        dict: Statistics: total_images, processed_images, failed_images, total_objects, failed_objects.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_device)

    import sam3
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    # Resolve BPE path: pkg_resources can return None when sam3 is not installed as a package
    sam3_dir = os.path.dirname(os.path.abspath(sam3.__file__))
    bpe_path = os.path.join(sam3_dir, "assets", "bpe_simple_vocab_16e6.txt.gz")
    if not os.path.isfile(bpe_path):
        bpe_path = os.path.join(os.path.dirname(sam3_dir), "assets", "bpe_simple_vocab_16e6.txt.gz")
    if not os.path.isfile(bpe_path):
        raise FileNotFoundError(
            f"SAM3 BPE vocab not found. Looked for assets/bpe_simple_vocab_16e6.txt.gz under {sam3_dir} and parent. "
            "Install the sam3 package or set the asset next to the sam3 package."
        )

    os.makedirs(output_dir, exist_ok=True)
    mask_dir = os.path.join(output_dir, "mask")
    os.makedirs(mask_dir, exist_ok=True)

    # Load JSONL
    with open(json_file_path, "r") as f:
        entries = [json.loads(line) for line in f]

    stats = {
        "total_images": len(entries),
        "processed_images": 0,
        "failed_images": 0,
        "total_objects": 0,
        "failed_objects": 0,
    }

    print("Loading SAM3 model...")
    model = build_sam3_image_model(bpe_path=bpe_path)
    processor = Sam3Processor(model, confidence_threshold=confidence_threshold)
    print("SAM3 model loaded.")

    for idx, entry in enumerate(entries):
        img_fn = entry.get("img_fn", "")
        img_id = entry.get("img_id", "")

        if not img_fn:
            stats["failed_images"] += 1
            continue

        caption_list = entry.get("Caption", [])
        if not caption_list or not isinstance(caption_list, list):
            stats["failed_images"] += 1
            continue

        caption = caption_list[0]
        if not caption or str(caption).strip().lower() == "none":
            stats["failed_images"] += 1
            continue

        image_path = find_image_by_name(image_base_path, img_fn)
        if not image_path:
            print(f"Warning: Image {img_fn} not found under {image_base_path}")
            stats["failed_images"] += 1
            continue

        print(f"Processing {idx + 1}/{len(entries)}: {img_fn}")

        try:
            image = Image.open(image_path)
            inference_state = processor.set_image(image)

            objects = [obj.strip() for obj in str(caption).split(",") if obj.strip()]
            objects = [o for o in objects if o.lower() != "none"]
            print(f"  Found {len(objects)} objects to segment")

            image_masks_count = 0
            for obj_name in objects:
                try:
                    output = processor.set_text_prompt(state=inference_state, prompt=obj_name)
                    masks = output["masks"]

                    if len(masks) == 0:
                        stats["failed_objects"] += 1
                        continue

                    original_image_name = Path(img_fn).stem
                    sanitized_obj_name = sanitize_filename(obj_name)

                    for mask_id, mask in enumerate(masks):
                        mask_np = mask.squeeze(0).cpu().numpy()
                        mask_binary = (mask_np > 0.5).astype(np.uint8) * 255
                        mask_image = Image.fromarray(mask_binary, mode="L")
                        mask_filename = f"{original_image_name}_{sanitized_obj_name}_mask_{mask_id}.png"
                        mask_path = os.path.join(mask_dir, mask_filename)
                        mask_image.save(mask_path)
                        image_masks_count += 1
                        stats["total_objects"] += 1

                except Exception as e:
                    print(f"    Error processing object '{obj_name}': {e}")
                    stats["failed_objects"] += 1

            stats["processed_images"] += 1
            print(f"  Saved {image_masks_count} mask(s) for this image")

        except Exception as e:
            print(f"Error processing image {img_fn}: {e}")
            stats["failed_images"] += 1

    return stats
