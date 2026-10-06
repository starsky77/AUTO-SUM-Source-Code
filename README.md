# Automatic Scene Understanding Map (A-SUM)

A pipeline for measuring the importance of each object in a scene for scene understanding. A-SUM detects objects, removes them via inpainting, compares scene descriptions before and after removal, and produces saliency maps showing which objects matter most for understanding the scene.

## Overview

A-SUM is an end-to-end system that:

1. **Detects objects** in images using a vision-language model (VLM)
2. **Segments objects** using SAM3 text-prompted segmentation
3. **Post-processes masks** (deduplication, grouping, dilation)
4. **Removes objects** through inpainting (MAT via IOPaint)
5. **Generates scene descriptions** for original and inpainted images
6. **Evaluates scene understanding** by comparing descriptions with embedding similarity
7. **Produces saliency maps** from per-object importance scores

## Pipeline Architecture

The main pipeline (`Src/auto_SUM.py`) runs eight steps:

| Step | Description |
|------|-------------|
| 1 | Generate multiple object-name lists per image (VLM) |
| 1b | Merge object lists into one deduplicated list (GPT-4o) |
| 2 | Segment objects with SAM3 |
| 3 | Post-process masks (dedup, grouping, dilation) |
| 4 | Inpaint each object removal (IOPaint / MAT) |
| 5 | Generate scene descriptions for original and inpainted images |
| 6 | Merge descriptions into a CSV |
| 7 | Compute similarity scores (Jasper embedding model) |
| 8 | Generate greyscale saliency maps at original image resolution |

Steps 7–8 are skipped if similarity scoring is disabled (see Usage).

## Directory Structure

```
ASUM_source_code/
├── README.md
├── Src/
│   ├── auto_SUM.py                 # Main pipeline entry point
│   ├── constants.py                
│   ├── heatmap_color_map.py        # Colored saliency maps (post-processing)
│   ├── heatmap_greyscale_map.py    # Greyscale saliency maps (post-processing)
│   ├── Image_Caption/
│   │   └── utils.py                # VLM captioning (OpenAI / Ovis2 )
│   ├── sam3/                       # SAM3 segmentation model
│   │   └── utils/
│   │       └── sam3_segmentation_utils.py
│   ├── mask_post_process/
│   │   └── mask_post_process_combined.py
│   └── Image_Inpaint/
│       └── inpainting_utils.py     # Batch inpainting via IOPaint
├── Cache/                          # Intermediate JSON/CSV outputs
└── Results/                        # Segmentation, masks, inpainting, final maps
```

## Installation

Run all commands from the `Src/` directory.

### 1. Python environment

Python 3.10+ with CUDA-capable GPU is recommended.

```bash
cd Src
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install opencv-python pandas numpy scikit-learn sentence-transformers tqdm jsonlines natsort openai transformers pillow
pip install iopaint
```

### 2. SAM3

Install the bundled SAM3 package and download its model weights:

```bash
cd sam3
pip install -e .
# Download SAM3 checkpoint weights as required by the sam3 package README
```

### 3. API keys and models

| Component | Requirement |
|-----------|-------------|
| Object list generation (Step 1) | OpenAI API key (`OPENAI_API_KEY`) — uses GPT-4o |
| Object list merging (Step 1b) | OpenAI API key |
| Scene descriptions (Step 5) | Ovis2 (default, local GPU) or OpenAI |
| Similarity scoring (Step 7) | Jasper model (`infgrad/jasper_en_vision_language_v1`, downloaded automatically) |
| Inpainting (Step 4) | IOPaint with MAT model (downloaded on first run) |

Set your OpenAI key:

```bash
export OPENAI_API_KEY="your-key-here"
```

## Usage

### Run the full pipeline

Edit the paths and parameters in `example_usage()` at the bottom of `Src/auto_SUM.py`, then:

```bash
cd Src
python auto_SUM.py
```

Or call `complete_object_removal_pipeline()` programmatically:

```python
from auto_SUM import complete_object_removal_pipeline

stats = complete_object_removal_pipeline(
    image_folder="/path/to/input/images",
    output_base_dir="/path/to/output",
    num_descriptions=5,       # scene descriptions per image
    num_namelists=2,          # object lists per image (merged in Step 1b)
    google_api_key="any",     # any non-empty value enables Step 7 (Jasper scoring)
    cuda_device=0,
    kernel_size=(24, 24),     # dilation kernel for mask post-processing
    inpainting_model="mat",
    remove_duplicates=True,
    apply_dilation=True,
    apply_grouping=True,
)
```

> **Note:** The `google_api_key` parameter is a legacy flag. Passing any non-empty string enables Step 7; scoring uses the local Jasper model, not a Google API.

### Generate saliency map visualizations (optional)

After the pipeline completes, use the standalone heatmap scripts for PsychoPy-formatted outputs. Edit the configuration block at the top of each script:

**Colored overlay (JET colormap):**

```bash
cd Src
python heatmap_color_map.py
```

**Greyscale (brighter = more important):**

```bash
cd Src
python heatmap_greyscale_map.py
```

Both scripts read:
- `scored_descriptions_*.csv` from `Cache/`
- Masks from `Results/.../mask_processed/for_vis/`
- Original images from your input folder

The pipeline itself also writes greyscale maps at original resolution to `Results/.../final_map/` during Step 8.

## Output Structure

```
Results/YYYYMMDD_HHMMSS/
├── segmentation_results/
│   └── mask/                   # Raw SAM3 masks
├── mask_processed/             # Post-processed masks
│   └── for_vis/                # Masks used for saliency map generation
├── inpainting_results/         # Inpainted images (one per object removal)
└── final_map/                  # Greyscale saliency maps (Step 8)

Cache/YYYYMMDD_HHMMSS/
├── object_descriptions_raw_*.jsonl
├── object_descriptions_*.jsonl
├── original_scene_descriptions_*.jsonl
├── inpainted_scene_descriptions_*.jsonl
├── merged_descriptions_*.csv
└── scored_descriptions_*.csv   # Per-object similarity scores
```

### Scoring

Each row in `scored_descriptions_*.csv` corresponds to one inpainted image (one object removed). The `mean_similarity_score` column is the mean pairwise cosine similarity between every inpainted scene description and every original scene description. Lower similarity means the object is more important for scene understanding. Saliency maps combine masks weighted by `(1 - mean_similarity_score)`.

## Script layout

**Pipeline (required to run `auto_SUM.py`):**

- `auto_SUM.py`
- `Image_Caption/utils.py`
- `sam3/utils/sam3_segmentation_utils.py` (+ SAM3 package)
- `mask_post_process/mask_post_process_combined.py`
- `Image_Inpaint/inpainting_utils.py`

**Post-processing (optional, run after the pipeline):**

- `heatmap_color_map.py` — colored PsychoPy-format saliency maps
- `heatmap_greyscale_map.py` — greyscale PsychoPy-format saliency maps
- `constants.py` — display layout constants used by both heatmap scripts (keep this file)

**SAM3 extras (not used by A-SUM inference):**

- `sam3/utils/test.py`, `test.ipynb`, `extract_seg*.py`, `show_boxes.py` — development utilities
- `sam3/scripts/` — SAM3 training and evaluation

## TODO

- Add support for object removal using the Nano Banana 2 API.
