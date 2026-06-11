import os
import cv2
import numpy as np
import pandas as pd
import constants

# --- Configuration (edit these paths) ---
images_folder = "/path/to/input/images"
masks_folder = "/path/to/Results/YYYYMMDD_HHMMSS/mask_processed/for_vis"
file_path = "/path/to/Cache/YYYYMMDD_HHMMSS/scored_descriptions_YYYYMMDD_HHMMSS.csv"
output_folder = "/path/to/output/colored_maps"

SHOW_COLORBAR = False
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
# ----------------------------------------

os.makedirs(output_folder, exist_ok=True)
df = pd.read_csv(file_path)


def resolve_image_path(folder, base_name):
    for ext in IMAGE_EXTENSIONS:
        path = os.path.join(folder, base_name + ext)
        if os.path.exists(path):
            return path
    return None


def extract_image_base(mask_filename):
    """Mask naming: {image_stem}_{object}_mask_{id}.png -> image_stem."""
    parts = str(mask_filename).split("_")
    return parts[0] if parts else ""


def create_colorbar(height, width=40, min_val=0.0, max_val=1.0):
    gradient = np.linspace(255, 0, height).astype(np.uint8)
    gradient = np.tile(gradient.reshape(-1, 1), (1, width))
    colorbar = cv2.applyColorMap(gradient, cv2.COLORMAP_JET)
    colorbar_rgb = cv2.cvtColor(colorbar, cv2.COLOR_BGR2RGB)

    padding = 60
    colorbar_with_text = np.ones((height, width + padding, 3), dtype=np.uint8) * 255
    colorbar_with_text[:, :width] = colorbar_rgb

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.4
    thickness = 1
    color = (0, 0, 0)

    max_text = f"{max_val:.2f}"
    (_, text_height), _ = cv2.getTextSize(max_text, font, font_scale, thickness)
    cv2.putText(colorbar_with_text, max_text,
                (width + 5, text_height + 5), font, font_scale, color, thickness, cv2.LINE_AA)

    min_text = f"{min_val:.2f}"
    cv2.putText(colorbar_with_text, min_text,
                (width + 5, height - 5), font, font_scale, color, thickness, cv2.LINE_AA)

    return colorbar_with_text


def overlay_heatmap(image, saliency_map, alpha=0.7):
    saliency_map = cv2.normalize(saliency_map, None, 0, 255, cv2.NORM_MINMAX)
    saliency_map = saliency_map.astype(np.uint8)
    heatmap = cv2.applyColorMap(255 - saliency_map, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
    return overlay


def place_on_psychopy_background(image_rgb):
    background = np.ones(constants.BACKGROUND_SIZE, np.uint8) * 128
    aspect_ratio = image_rgb.shape[1] / image_rgb.shape[0]
    dim = (int(aspect_ratio * constants.IMG_HEIGHT), constants.IMG_HEIGHT)
    h, w = constants.IMG_HEIGHT, dim[0]
    start = [constants.Psych2CV[0] - int(h / 2), constants.Psych2CV[1] - int(w / 2)]
    if start[1] < 0:
        start[1] = 0

    resized = cv2.resize(image_rgb, dim, interpolation=cv2.INTER_AREA)
    if resized.shape[1] > 1280:
        resized = resized[:, :1280, :]

    background[start[0]:start[0] + h, start[1]:start[1] + w, :] = resized
    return background[start[0]:start[0] + h, start[1]:start[1] + w], h


saliency_maps = {}

for _, row in df.iterrows():
    mask_filename = row["img_fn"]
    if isinstance(mask_filename, str) and mask_filename.startswith("processed_"):
        mask_filename = mask_filename[len("processed_"):]

    score = row["representative_similarity_score"]
    if pd.isna(score):
        continue

    image_base = extract_image_base(mask_filename)
    image_path = resolve_image_path(images_folder, image_base)
    mask_path = os.path.join(masks_folder, mask_filename)

    if image_path is None or not os.path.exists(mask_path):
        continue

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        continue

    if image_base not in saliency_maps:
        saliency_maps[image_base] = np.zeros_like(mask, dtype=np.float32)
    saliency_maps[image_base] = np.maximum(
        saliency_maps[image_base], mask.astype(np.float32) * (1 - float(score))
    )

for image_base, saliency_map in saliency_maps.items():
    image_path = resolve_image_path(images_folder, image_base)
    output_path = os.path.join(output_folder, f"saliency_{image_base}.jpg")

    if image_path is None:
        print(f"File missing: {image_base}")
        continue

    image = cv2.imread(image_path)
    if image is None:
        continue
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    overlay = overlay_heatmap(image, saliency_map)
    final_heatmap, h = place_on_psychopy_background(overlay)

    if SHOW_COLORBAR:
        colorbar = create_colorbar(h, width=40,
                                   min_val=float(np.min(saliency_map)),
                                   max_val=float(np.max(saliency_map)))
        final_heatmap = np.hstack([final_heatmap, colorbar])

    cv2.imwrite(output_path, cv2.cvtColor(final_heatmap, cv2.COLOR_RGB2BGR))
    print(f"Saved: {output_path}")
