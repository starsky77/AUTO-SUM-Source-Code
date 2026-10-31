"""
Draw bounding boxes on an image to see where they are (no model loading).
Box format: xywh, e.g. [[x, y, w, h], ...].
"""
import argparse
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt

from sam3.visualization_utils import draw_box_on_image


def clip_box_xywh_to_image(box_xywh: list, width: int, height: int) -> list:
    """Clip box [x, y, w, h] to image bounds for drawing."""
    x, y, w, h = box_xywh[0], box_xywh[1], box_xywh[2], box_xywh[3]
    x = max(1, min(x, width - 2))
    y = max(1, min(y, height - 2))
    w = max(0, min(w, width - 1 - x))
    h = max(0, min(h, height - 1 - y))
    return [x, y, w, h]


def main():
    parser = argparse.ArgumentParser(description="Draw boxes on an image to see where they are")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    parser.add_argument(
        "--boxes",
        type=str,
        required=True,
        help='Boxes in xywh, e.g. "[[485,0,835,515],[10,10,100,100]]"',
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help='Optional: "[True,False]" — green=True, red=False. Default: all green.',
    )
    parser.add_argument("--save", type=str, default=None, help="Save result image to this path")
    parser.add_argument("--no-show", action="store_true", help="Do not open display window")
    args = parser.parse_args()

    boxes = eval(args.boxes)
    if not isinstance(boxes, list):
        boxes = [boxes]
    if boxes and isinstance(boxes[0], (int, float)):
        boxes = [boxes]

    labels = eval(args.labels) if args.labels else [True] * len(boxes)
    if len(labels) != len(boxes):
        labels = [True] * len(boxes)

    img = Image.open(args.image).convert("RGB")
    width, height = img.size

    for box_xywh, label in zip(boxes, labels):
        color = (0, 255, 0) if label else (255, 0, 0)
        clipped = clip_box_xywh_to_image(box_xywh, width, height)
        if clipped[2] > 0 and clipped[3] > 0:
            img = draw_box_on_image(img, clipped, color)

    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        img.save(args.save)
        print(f"Saved to {args.save}")

    if not args.no_show:
        plt.imshow(img)
        plt.axis("off")
        plt.title("Green = positive, Red = negative")
        plt.show()


if __name__ == "__main__":
    main()
