import torch
import os
from pathlib import Path
#################################### For Image ####################################
from PIL import Image
import numpy as np
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.visualization_utils import draw_box_on_image, normalize_bbox, plot_results
# Load the model
model = build_sam3_image_model()
processor = Sam3Processor(model)
# Load an image
image_path = "/path/to/test_image/000000001268.jpg"
image = Image.open(image_path)
inference_state = processor.set_image(image)
# Prompt the model with text
prompt = "brown handbag"
output = processor.set_text_prompt(state=inference_state, prompt=prompt)

# Get the masks, bounding boxes, and scores
masks, boxes, scores = output["masks"], output["boxes"], output["scores"]

# Create output directory for masks
output_dir = Path("/path/to/output/saved_masks")
output_dir.mkdir(parents=True, exist_ok=True)

# Extract original image name (without extension)
original_image_name = Path(image_path).stem

# Sanitize prompt text for filename (replace spaces and special chars with underscores)
mask_name = prompt.replace(" ", "_").replace("/", "_").replace("\\", "_")

# Save each mask
for mask_id, mask in enumerate(masks):
    # Convert mask tensor to numpy array
    mask_np = mask.squeeze(0).cpu().numpy()
    # Convert to binary mask (0 or 255) for better visibility
    mask_binary = (mask_np > 0.5).astype(np.uint8) * 255
    # Convert to PIL Image
    mask_image = Image.fromarray(mask_binary, mode='L')
    # Create filename: {original_image_name}_{mask_name}_{mask_id}
    mask_filename = f"{original_image_name}_{mask_name}_{mask_id}.png"
    mask_path = output_dir / mask_filename
    # Save the mask
    mask_image.save(mask_path)
    print(f"Saved mask to: {mask_path}")

# save the masks as images (visualization)
plot_results(image, output)