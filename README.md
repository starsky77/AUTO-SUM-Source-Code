# Automatic Scene Understanding Map (A-SUM)

[[Paper (arXiv)]](https://arxiv.org/pdf/2610.15467) | [[Project Webpage]](https://starsky77.github.io/Semantic-Saliency/)

A-SUM measures how important each object in a scene is for understanding what is happening in the image. Given a folder of images, A-SUM automatically detects objects, removes each object one by one using AI inpainting, compares scene descriptions before and after removal, and outputs **saliency maps** and **per-object importance scores (CSV)** that you can directly inspect or analyze in Excel, R, SPSS, or Python.

---

## How A-SUM Works

The pipeline runs 8 automatic steps for each image:

| Step | What it does | Model / Service used |
|------|--------------|----------------------|
| **1** | Lists foreground objects in the image (multiple times for reliability) | OpenAI GPT-4o (cloud API) |
| **1b** | Merges and deduplicates the object lists into one clean list | OpenAI GPT-4o (cloud API) |
| **2** | Segments each listed object into a pixel mask | SAM3 (local GPU) |
| **3** | Post-processes masks (removes duplicates, groups nearby parts, dilates edges) | OpenCV (CPU) |
| **4** | Removes each object from the image via inpainting | IOPaint / MAT (local GPU) |
| **5** | Writes scene descriptions for the original image and every object-removed image | Ovis2-8B (default, local GPU) or OpenAI GPT-4o |
| **6** | Pairs original and object-removed descriptions into a table | Python / Pandas |
| **7** | Measures how much the scene description changed after removing each object | Jasper embedding model (local GPU) |
| **8** | Combines masks weighted by `(1 - similarity)` into a final greyscale saliency map | OpenCV (CPU) |

---

## Before You Start (Checklist)

Please make sure you have the following ready before installing:

### 1. Computer / Server Requirements
- **Operating System**: Linux (`x86_64` — e.g., Ubuntu 20.04/22.04/24.04 or university Linux GPU server).
- **GPU**: An **NVIDIA GPU** with CUDA 12.x drivers.
  - To check your GPU and driver, open a terminal and run:
    ```bash
    nvidia-smi
    ```
  - **GPU Memory (VRAM)**: The default local **Ovis2-8B** model requires **~18–24 GB VRAM** (e.g., RTX 3090, RTX 4090, A5000, A6000, A100). If your GPU has less memory (e.g., 12–16 GB), you can still run A-SUM by switching Step 5 to OpenAI (see [Using OpenAI for Step 5](#optional-using-openai-instead-of-local-ovis2-for-gpus-with-24-gb-vram)).
- **Disk Space**: At least **40 GB of free space** (~10 GB for the software environment + ~25–30 GB for model weights downloaded automatically on first run).

### 2. Conda (Miniconda)
A-SUM runs inside an isolated Python environment managed by **Conda** so it will not affect any other software on your computer.
- Check if Conda is already installed:
  ```bash
  conda --version
  ```
- If you see `command not found`, install **Miniconda** (free, takes ~2 minutes): [https://docs.anaconda.com/miniconda/](https://docs.anaconda.com/miniconda/), then close and reopen your terminal.

### 3. Two Accounts & Access Tokens
1. **OpenAI API Key** (required for Step 1 & 1b):
   - Create an account and generate an API key at [https://platform.openai.com/api-keys](https://platform.openai.com/api-keys) (starts with `sk-...`).
   - Make sure your OpenAI API account has billing enabled with a small credit balance.
2. **HuggingFace Account + SAM3 Access Approval** (free, required once for Step 2):
   - SAM3 (`facebook/sam3`) is a **gated model** hosted by Meta on HuggingFace.
   - Step A: Create a free account at [https://huggingface.co/join](https://huggingface.co/join).
   - Step B: Visit [https://huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3) and click to **request access** to the model weights. Wait until your request is approved.
   - Step C: Create a **Read** access token at [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (starts with `hf_...`) and save it for the login step below.

---

## Installation

### Recommended: One-Command Automatic Setup (`setup_env.sh`)

We provide a tested setup script (`setup_env.sh`) that handles all package versions, installs the bundled SAM3 package, installs the prebuilt `flash-attn` wheel for Ovis2 (no C++/CUDA compilation required), and automatically verifies the environment.

1. Open a terminal and go into the `ASUM_source_code` folder:
   ```bash
   cd /path/to/ASUM_source_code
   ```

2. Run the setup script:
   ```bash
   bash setup_env.sh
   ```
   This creates a Conda environment named `asum` (Python 3.11) and takes about **3–5 minutes** depending on your internet speed.

#### Useful `setup_env.sh` Options
| Option | Meaning |
|--------|---------|
| `--name my_env` | Use a custom Conda environment name (default: `asum`) |
| `--prefix /path/to/env` | Install the environment at a specific folder path (overrides `--name`) |
| `--python 3.11` or `3.12` | Choose Python version (default: `3.11`, recommended because all packages install from prebuilt wheels without needing a C compiler) |
| `--skip-flash-attn` | Skip installing `flash-attn` (only if you plan to use OpenAI instead of local Ovis2 in Step 5) |
| `--force` | Delete and recreate the environment if it already exists |

When `setup_env.sh` finishes, you should see:
```text
All Python imports succeeded!
iopaint CLI           : OK
pip dependency check  : OK (no conflicts)
A-SUM environment setup complete!
```

<details>
<summary><strong>Manual Installation (only if you prefer not to use setup_env.sh)</strong></summary>

The order and version pins below are important to avoid known conflicts between `iopaint`, `transformers`, `sentence-transformers`, `setuptools`, `sam3`, and `flash-attn`:

```bash
# 1. Create and activate Conda environment (Python 3.11 recommended)
conda create -y -n asum python=3.11
conda activate asum

# 2. Pin setuptools<81 (SAM3 requires pkg_resources, removed in setuptools>=82)
pip install "setuptools<81" wheel

# 3. Install PyTorch 2.6.0 with CUDA 12.4
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124

# 4. Install IOPaint 1.6.0 first (pins huggingface-hub==0.25.2 and Pillow==9.5.0)
pip install iopaint==1.6.0

# 5. Install compatible core libraries
pip install \
  "transformers==4.48.3" \
  "huggingface-hub==0.25.2" \
  "sentence-transformers==4.1.0" \
  "numpy<2" \
  opencv-python pandas scikit-learn tqdm jsonlines natsort openai

# 6. Install bundled SAM3 and its runtime dependencies
cd Src/sam3
pip install -e .
pip install decord pycocotools
cd ../..

# 7. Install prebuilt flash-attn 2.7.4.post1 wheel (for local Ovis2-8B)
#    (If using Python 3.12, replace both occurrences of cp311 with cp312)
pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1%2Bcu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
```
</details>

---

## One-Time Setup: Activate Environment, Login & API Key

> **Reminder:** Whenever you open a new terminal window, always activate the Conda environment first!

### 1. Activate the Environment
```bash
conda activate asum
# Or, if you used --prefix:
# conda activate /path/to/your/asum
```
You should see `(asum)` (or your path) appear at the beginning of your terminal prompt.

### 2. Log in to HuggingFace (One Time Only)
Make sure your access request to [facebook/sam3](https://huggingface.co/facebook/sam3) has been approved, then run:

```bash
huggingface-cli login
```
Paste your HuggingFace Read token (`hf_...`) when prompted and press Enter.

> **Note:** Use `huggingface-cli login` (not `hf auth login`), because this environment uses `huggingface-hub 0.25.2` for IOPaint compatibility.

### 3. Set Your OpenAI API Key
In the terminal where you will run A-SUM:

```bash
export OPENAI_API_KEY="sk-your-actual-openai-key-here"
```
If you keep `OPENAI_API_KEY="sk-..."` saved in a private file (for example `/home/yourname/OPENAI_KEY`), you can load it safely with:
```bash
set -a && source /home/yourname/OPENAI_KEY && set +a
```

---

## Quick Test (Run on the Included Sample Image)

Before running on your own dataset, test that everything works using the sample image already bundled in `asset/test_img/image1.jpg`:

```bash
cd /path/to/ASUM_source_code/Src
python auto_SUM.py
```

**What to expect:**
- **First run**: Automatically downloads SAM3 (~3.4 GB), MAT (~250 MB), Ovis2-8B (~16 GB), and Jasper (~4 GB). Depending on your internet connection, downloading can take **10–30 minutes**.
- **Later runs**: Models load from local cache; processing `image1.jpg` takes **~3–4 minutes** on an RTX 4090.
- When you see `PIPELINE COMPLETE`, check the generated files:
  - **Final saliency map**: `ASUM_source_code/output/Results/<YYYYMMDD_HHMMSS>/final_map/saliency_image1.jpg`
  - **Per-object scores table**: `ASUM_source_code/output/Cache/<YYYYMMDD_HHMMSS>/scored_descriptions_<YYYYMMDD_HHMMSS>.csv`

---

## Running A-SUM on Your Own Images

### Important: Prepare Your Image Filenames First!

> ⚠️ **CRITICAL RULE: Do NOT put underscores (`_`) in your image filenames!**
>
> A-SUM parses mask filenames by splitting on `_` to match each mask back to its original image. Filenames containing underscores will cause Steps 4, 6, and 8 to fail to match masks and produce empty outputs.
>
> - ✅ **Good filenames**: `image1.jpg`, `stim01.png`, `kitchenA.jpg`, `trial-02.png`
> - ❌ **Bad filenames**: `exp1_trial2.jpg`, `scene_01.png`, `my_photo.jpg`

- Supported image formats: `.jpg`, `.jpeg`, `.png`
- Place all images you want to process inside a single folder (e.g., `/path/to/my_images`).

### Recommended Way: Command-Line Tool (`run_auto_SUM.py`)

You do **not** need to edit any Python code. With your Conda environment activated and `OPENAI_API_KEY` set, run:

```bash
python /path/to/ASUM_source_code/Src/run_auto_SUM.py \
    --image-folder /path/to/my_images \
    --output-base-dir /path/to/my_output \
    --num-descriptions 5 \
    --num-namelists 2 \
    --cuda-device 0
```

#### Parameter Guide

| Parameter | Required? | Plain-Language Explanation |
|-----------|-----------|----------------------------|
| `--image-folder` | Yes | Path to the folder containing your input images |
| `--output-base-dir` | Yes | Folder where `Results/` and `Cache/` will be created |
| `--num-descriptions` | No (default: `3`, recommended: `5`) | How many scene descriptions to generate per image (more = smoother, more stable scores, but slower) |
| `--num-namelists` | No (default: `3`, recommended: `2`) | How many times GPT-4o lists objects per image before merging duplicates |
| `--cuda-device` | No (default: `0`) | Which GPU to use. If you have one GPU, keep `0`. *(On a multi-GPU server, to run on GPU 1, prefix the command with `CUDA_VISIBLE_DEVICES=1` and keep `--cuda-device 0`.)* |

<details>
<summary><strong>Alternative: Calling A-SUM from Python</strong></summary>

Make sure your current working directory is `Src/` before importing `auto_SUM`:

```python
import os
os.chdir("/path/to/ASUM_source_code/Src")

from auto_SUM import complete_object_removal_pipeline

stats = complete_object_removal_pipeline(
    image_folder="/path/to/my_images",
    output_base_dir="/path/to/my_output",
    num_descriptions=5,
    num_namelists=2,
    cuda_device=0,
    kernel_size=(24, 24),      # mask dilation kernel before inpainting
    inpainting_model="mat",
    remove_duplicates=True,
    apply_dilation=True,
    apply_grouping=True,
)
```
</details>

### Optional: Using OpenAI Instead of Local Ovis2 (for GPUs with <24 GB VRAM)

If your GPU does not have enough VRAM to load `Ovis2-8B` locally (Step 5), you can use OpenAI's GPT-4o API for Step 5 instead:
1. Open `Src/auto_SUM.py`.
2. Around lines 527–554 (Step 5: both original and inpainted `vlm_QAs_to_json(...)` calls), uncomment the two lines:
   ```python
   model="gpt-4o",
   model_type="openai",
   ```
3. Save the file and run A-SUM as usual.

> **Note about `ovis2.5`:** Do **not** uncomment `model_type="ovis2.5"` in `Src/auto_SUM.py` inside this environment. `Ovis2.5-9B` requires `transformers >= 4.51.3`, which conflicts with `iopaint 1.6.0`'s pinned `huggingface-hub==0.25.2`. Use the default `ovis2` (`Ovis2-8B`) or `openai`.

---

## Understanding Your Outputs

Every run creates a timestamped subfolder (`YYYYMMDD_HHMMSS`) inside your output directory so previous runs are never overwritten:

```text
<output_base_dir>/
├── Results/
│   └── YYYYMMDD_HHMMSS/
│       ├── segmentation_results/mask/   # Raw object masks from SAM3
│       ├── mask_processed/              # Dilated masks used for inpainting
│       │   └── for_vis/                 # Clean pre-dilation masks used for saliency maps
│       ├── inpainting_results/          # Object-removed images (one per object mask)
│       └── final_map/                   # ⭐ Final greyscale saliency maps (original resolution)
└── Cache/
    └── YYYYMMDD_HHMMSS/
        ├── object_descriptions_raw_*.jsonl
        ├── object_descriptions_*.jsonl
        ├── original_scene_descriptions_*.jsonl
        ├── inpainted_scene_descriptions_*.jsonl
        ├── merged_descriptions_*.csv
        └── scored_descriptions_*.csv    # ⭐ Final per-object similarity scores table
```

### How to Read the Main Results

1. **`final_map/saliency_<image_name>.jpg`**
   - A greyscale image at the exact resolution of your original image.
   - **Brighter (whiter) regions = more important** for understanding the scene. Black = background / not detected as a foreground object.

2. **`Cache/.../scored_descriptions_*.csv`**
   - Can be opened directly in **Excel, R, SPSS, or Python**.
   - Each row corresponds to **one removed object** (`img_fn`, e.g., `processed_image1_raccoon_mask_0.png`).
   - `Original_Caption`: list of descriptions of the original scene.
   - `Caption`: list of descriptions after removing that object.
   - `mean_similarity_score`: average cosine similarity (0 to 1) between every removed-scene description and every original-scene description.
     - **Lower `mean_similarity_score` = removing this object changed the scene meaning more = MORE IMPORTANT.**
     - Saliency maps weight each object mask by **`1 - mean_similarity_score`**.

---

## Optional: Generating Colored / PsychoPy-Formatted Heatmaps

After the main pipeline finishes, you can optionally generate colored JET-colormap overlays or PsychoPy-formatted greyscale maps:

1. Open `Src/heatmap_color_map.py` (for colored overlay) or `Src/heatmap_greyscale_map.py` (for PsychoPy greyscale) in any text editor.
2. Edit the 4 path lines at the top of the file:
   ```python
   images_folder = "/path/to/my_images"
   masks_folder  = "/path/to/my_output/Results/YYYYMMDD_HHMMSS/mask_processed/for_vis"
   file_path     = "/path/to/my_output/Cache/YYYYMMDD_HHMMSS/scored_descriptions_YYYYMMDD_HHMMSS.csv"
   output_folder = "/path/to/my_output/colored_maps"
   ```
3. Run from inside `Src/`:
   ```bash
   cd /path/to/ASUM_source_code/Src
   python heatmap_color_map.py
   # or
   python heatmap_greyscale_map.py
   ```

---

## Troubleshooting & FAQ

| What you see | Cause | How to fix |
|--------------|-------|------------|
| `Error code: 401 - Incorrect API key` or `Generated object descriptions for 0 images` | `OPENAI_API_KEY` is missing, expired, has extra quotes/spaces, or includes `OPENAI_API_KEY=` inside the value | Re-set with `export OPENAI_API_KEY="sk-..."` (or `set -a && source /path/to/keyfile && set +a`) and verify `echo ${OPENAI_API_KEY:0:7}` prints `sk-proj` or `sk-...` |
| `401` / `403` / `GatedRepoError` in Step 2 (SAM3) | You haven't requested/received access to `facebook/sam3` or haven't logged in | Request access at [https://huggingface.co/facebook/sam3](https://huggingface.co/facebook/sam3), wait for approval, then run `huggingface-cli login` |
| `hf: command not found` when following SAM3 docs | `huggingface-hub 0.25.2` provides `huggingface-cli`, not `hf` | Run `huggingface-cli login` instead |
| `Extracted 0 images` in Step 4, `Matched 0 pairs` in Step 6, or empty `final_map/` | Input image filenames contain underscores (`_`), e.g., `scene_01.jpg` | Rename input images to remove underscores (e.g., `scene01.jpg` or `scene-01.jpg`) and rerun |
| `CUDA out of memory` in Step 5 (Ovis2) | GPU has less than ~18–24 GB free VRAM | Close other GPU jobs (check `nvidia-smi`), or switch Step 5 to OpenAI API (see section above) |
| `No space left on device` during install or first run | Home directory disk quota is full | Use `bash setup_env.sh --prefix /large_disk/asum` and `export HF_HOME=/large_disk/hf_cache` |
| First run looks stuck / very slow | Downloading ~25–30 GB of model weights in the background | Wait for the download progress bars to finish; subsequent runs use the local cache |
| `FileNotFoundError` / `ModuleNotFoundError` when running `python Src/auto_SUM.py` | `auto_SUM.py` expects current directory to be `Src/` | Run `cd Src && python auto_SUM.py`, or use `python Src/run_auto_SUM.py ...` |

**Still stuck or running into another issue?** Feel free to open a GitHub issue in this repository, or email the first author directly at [ziqiwen@ucsb.edu](mailto:ziqiwen@ucsb.edu).

---

## Project Directory Structure

```text
ASUM_source_code/
├── README.md                       # Installation and usage guide
├── setup_env.sh                    # One-command Conda environment installer
├── asset/
│   └── test_img/
│       └── image1.jpg              # Bundled sample image for quick testing
├── output/                         # Default output directory for example_usage()
└── Src/
    ├── run_auto_SUM.py             # Recommended CLI entry point
    ├── auto_SUM.py                 # Main 8-step pipeline
    ├── constants.py                # Display layout constants for heatmap scripts
    ├── heatmap_color_map.py        # Optional colored saliency map generator
    ├── heatmap_greyscale_map.py    # Optional PsychoPy greyscale saliency map generator
    ├── Image_Caption/
    │   └── utils.py                # VLM captioning (OpenAI / Ovis2)
    ├── sam3/                       # Bundled SAM3 segmentation package
    │   └── utils/
    │       └── sam3_segmentation_utils.py
    ├── mask_post_process/
    │   └── mask_post_process_combined.py
    └── Image_Inpaint/
        └── inpainting_utils.py     # Batch inpainting via IOPaint (MAT)
```

## TODO

- Add support for object removal using the Nano Banana 2 API.
- Add support for other open-source VLMs during scene description.
