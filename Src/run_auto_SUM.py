#!/usr/bin/env python3
"""
Command-line entry point for the ASUM object removal pipeline.

Usage:
    python run_auto_SUM.py \\
        --image-folder /path/to/images \\
        --output-base-dir /path/to/output \\
        --num-descriptions 5 \\
        --num-namelists 2
"""

import argparse
import os
import sys


def _ensure_src_cwd():
    """Run from Src/ so auto_SUM.py path imports resolve correctly."""
    src_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(src_dir)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run the complete ASUM object removal pipeline."
    )
    parser.add_argument(
        "--image-folder",
        required=True,
        help="Path to the folder containing input images.",
    )
    parser.add_argument(
        "--output-base-dir",
        required=True,
        help="Base directory for pipeline outputs (Cache/ and Results/ subdirs).",
    )
    parser.add_argument(
        "--num-descriptions",
        type=int,
        default=3,
        help="Number of scene descriptions per image (default: 3).",
    )
    parser.add_argument(
        "--num-namelists",
        type=int,
        default=3,
        help="Number of object name lists per image before merging (default: 3).",
    )
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=0,
        help="CUDA device index (default: 0).",
    )
    parser.add_argument(
        "--google-api-key",
        default=None,
        help="API key to enable similarity scoring (default: GOOGLE_API_KEY env var).",
    )
    return parser.parse_args()


def validate_args(args):
    image_folder = os.path.abspath(args.image_folder)
    output_base_dir = os.path.abspath(args.output_base_dir)

    if not os.path.isdir(image_folder):
        raise SystemExit(f"Error: image folder does not exist: {image_folder}")

    if args.num_descriptions < 1:
        raise SystemExit("Error: --num-descriptions must be >= 1")

    if args.num_namelists < 1:
        raise SystemExit("Error: --num-namelists must be >= 1")

    os.makedirs(output_base_dir, exist_ok=True)
    return image_folder, output_base_dir


def main():
    args = parse_args()
    image_folder, output_base_dir = validate_args(args)

    _ensure_src_cwd()
    from auto_SUM import complete_object_removal_pipeline

    google_api_key = args.google_api_key or os.environ.get("GOOGLE_API_KEY")

    stats = complete_object_removal_pipeline(
        image_folder=image_folder,
        output_base_dir=output_base_dir,
        num_descriptions=args.num_descriptions,
        num_namelists=args.num_namelists,
        google_api_key=google_api_key,
        cuda_device=args.cuda_device,
    )
    return stats


if __name__ == "__main__":
    main()
