"""
Single-image segmentation with one text prompt and optional positive/negative box prompts.
Input: one image path, one text prompt, and a list of boxes (xywh) with labels (True=positive, False=negative).
"""
import torch
import argparse
from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model.box_ops import box_xywh_to_cxcywh
from sam3.visualization_utils import draw_box_on_image, normalize_bbox


def clip_box_xywh_to_image(box_xywh: list, width: int, height: int) -> list:
    """Clip box [x, y, w, h] to image bounds. draw_box_on_image uses x-1, y-1, x+w, y+h,
    so we keep a 1-pixel margin to avoid index errors."""
    x, y, w, h = box_xywh[0], box_xywh[1], box_xywh[2], box_xywh[3]
    x = max(1, min(x, width - 2))
    y = max(1, min(y, height - 2))
    w = max(0, min(w, width - 1 - x))
    h = max(0, min(h, height - 1 - y))
    return [x, y, w, h]


def run_single_image_segmentation(
    image_path: str,
    text_prompt: str,
    box_input_xywh: list,
    box_labels: list,
    confidence_threshold: float = 0.4,
    show_boxes: bool = True,
    output_mask_dir: str | None = None,
    save_visualization: str | None = None,
):
    """
    Run SAM3 segmentation on a single image with one text prompt and box prompts.

    Args:
        image_path: Path to the input image.
        text_prompt: Text description of what to segment.
        box_input_xywh: List of boxes in xywh format, e.g. [[x,y,w,h], ...].
        box_labels: List of bools; True = positive box, False = negative box.
        confidence_threshold: Mask confidence threshold.
        show_boxes: If True, display image with boxes drawn (green=positive, red=negative).
        output_mask_dir: If set, save predicted masks as PNGs in this directory.
        save_visualization: If set, save the image with boxes drawn to this path (uses visualization_utils).

    Returns:
        inference_state with keys "masks", "boxes", "scores".
    """
    if len(box_input_xywh) != len(box_labels):
        raise ValueError("box_input_xywh and box_labels must have the same length.")

    # Load model (expensive; in a real app you'd load once and reuse)
    print("Loading SAM3 model...")
    model = build_sam3_image_model()
    processor = Sam3Processor(model, confidence_threshold=confidence_threshold)
    print("Model loaded.")

    # Load image and get size
    img0 = Image.open(image_path).convert("RGB")
    width, height = img0.size

    # Set image and reset prompts
    inference_state = processor.set_image(img0)
    processor.reset_all_prompts(inference_state)

    # Set text prompt
    inference_state = processor.set_text_prompt(text_prompt, inference_state)

    # Convert boxes to normalized cxcywh and add as geometric prompts
    box_tensor = torch.tensor(box_input_xywh, dtype=torch.float32).view(-1, 4)
    box_input_cxcywh = box_xywh_to_cxcywh(box_tensor)
    norm_boxes_cxcywh = normalize_bbox(box_input_cxcywh, width, height)

    norm_boxes_cxcywh = norm_boxes_cxcywh.tolist()

    for box, label in zip(norm_boxes_cxcywh, box_labels):
        inference_state = processor.add_geometric_prompt(
            state=inference_state, box=box, label=label
        )

    # Optional: draw boxes on image (visualization_utils), show and/or save
    if show_boxes or save_visualization:
        image_with_box = img0.copy()
        for i in range(len(box_input_xywh)):
            color = (0, 255, 0) if box_labels[i] else (255, 0, 0)
            box_clipped = clip_box_xywh_to_image(
                box_input_xywh[i], width, height
            )
            image_with_box = draw_box_on_image(
                image_with_box, box_clipped, color
            )
        if save_visualization:
            Path(save_visualization).parent.mkdir(parents=True, exist_ok=True)
            image_with_box.save(save_visualization)
            print(f"Saved visualization to {save_visualization}")
        if show_boxes:
            plt.imshow(image_with_box)
            plt.axis("off")
            plt.title(f"Prompt: {text_prompt}")
            plt.show()

    # Optionally save masks
    if output_mask_dir:
        Path(output_mask_dir).mkdir(parents=True, exist_ok=True)
        masks = inference_state["masks"]
        for idx, mask in enumerate(masks):
            mask_np = mask.squeeze(0).cpu().numpy()
            mask_binary = (mask_np > 0.5).astype(np.uint8) * 255
            mask_image = Image.fromarray(mask_binary, mode="L")
            stem = Path(image_path).stem
            mask_image.save(Path(output_mask_dir) / f"{stem}_mask_{idx}.png")
        print(f"Saved {len(masks)} mask(s) to {output_mask_dir}")

    return inference_state


def main():
    parser = argparse.ArgumentParser(
        description="Single-image segmentation with text + box prompts"
    )
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text prompt describing what to segment",
    )
    parser.add_argument(
        "--boxes",
        type=str,
        default="[[480,290,110,360],[370,280,115,375]]",
        help="Boxes in xywh format as a Python list of lists, e.g. '[[x,y,w,h],[...]]'",
    )
    parser.add_argument(
        "--box-labels",
        type=str,
        default="[True,False]",
        help="Per-box labels: True=positive, False=negative, e.g. '[True,False]'",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.4,
        help="Confidence threshold for masks",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not show the image with boxes",
    )
    parser.add_argument(
        "--save-masks",
        type=str,
        default=None,
        help="Directory to save predicted masks",
    )
    parser.add_argument(
        "--save-viz",
        type=str,
        default=None,
        help="Save the image with boxes drawn (visualization) to this path",
    )
    args = parser.parse_args()

    # Parse boxes and labels (safe eval of list literals)
    box_input_xywh = eval(args.boxes)
    box_labels = eval(args.box_labels)

    if not isinstance(box_input_xywh, list) or not isinstance(box_labels, list):
        raise ValueError("--boxes and --box-labels must be Python list literals.")
    if len(box_input_xywh) != len(box_labels):
        raise ValueError("Number of boxes and box-labels must match.")

    run_single_image_segmentation(
        image_path=args.image,
        text_prompt=args.prompt,
        box_input_xywh=box_input_xywh,
        box_labels=box_labels,
        confidence_threshold=args.confidence,
        show_boxes=not args.no_show,
        output_mask_dir=args.save_masks,
        save_visualization=args.save_viz,
    )


if __name__ == "__main__":
    main()
