import os
import sys
import json
import pandas as pd
import time
import importlib.util
from datetime import datetime
import cv2
import numpy as np

# Add paths for imports
sys.path.append(os.path.join(os.getcwd(), "Image_Caption"))
sys.path.append(os.path.join(os.getcwd(), "Grounded-Segment-Anything"))
sys.path.append(os.path.join(os.getcwd(), "mask_post_process"))
sys.path.append(os.path.join(os.getcwd(), "Image_Inpaint"))


from openai import OpenAI
from Image_Caption.utils import vlm_QAs_to_json, merge_captions


# spec = importlib.util.spec_from_file_location(
#     "segmentation_utils", 
#     os.path.join(os.getcwd(), "Grounded-Segment-Anything", "segmentation_utils.py")
# )
# segmentation_utils = importlib.util.module_from_spec(spec)
# spec.loader.exec_module(segmentation_utils)
# process_json_to_segmentation = segmentation_utils.process_json_to_segmentation

spec = importlib.util.spec_from_file_location(
    "sam3_segmentation_utils",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam3", "utils", "sam3_segmentation_utils.py")
)
sam3_segmentation_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sam3_segmentation_utils)
process_json_to_segmentation = sam3_segmentation_utils.process_json_to_segmentation

spec = importlib.util.spec_from_file_location(
    "mask_post_process_combined", 
    os.path.join(os.getcwd(), "mask_post_process", "mask_post_process_combined.py")
)
mask_post_process_combined = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mask_post_process_combined)
process_masks_combined = mask_post_process_combined.process_masks_combined


spec = importlib.util.spec_from_file_location(
    "inpainting_utils", 
    os.path.join(os.getcwd(), "Image_Inpaint", "inpainting_utils.py")
)
inpainting_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inpainting_utils)
run_inpainting_batch = inpainting_utils.run_inpainting_batch


def ensure_man_woman_in_caption(caption_str):
    """
    If any word in the comma-separated caption contains 'man', 'woman', or 'none'
    (case-insensitive), append ', man, woman' to the caption.
    """
    if not caption_str or not isinstance(caption_str, str):
        return caption_str
    words = [w.strip() for w in caption_str.split(",")]
    for w in words:
        wl = w.lower()
        if "man" in wl or "woman" in wl or "men" in wl or "women" in wl or "none" in wl:
            if not caption_str.rstrip().endswith(", man, woman"):
                return caption_str.rstrip() + ", man, woman"
            break
    return caption_str


def json_to_csv(json_file_path, csv_file_path):
    """
    Convert JSONL file to CSV format.
    
    Args:
        json_file_path (str): Path to input JSONL file
        csv_file_path (str): Path to output CSV file
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        data = []
        with open(json_file_path, 'r') as f:
            for line in f:
                data.append(json.loads(line))
        
        df = pd.DataFrame(data)
        df.to_csv(csv_file_path, index=False)
        print(f"Converted {json_file_path} to {csv_file_path}")
        return True
    except Exception as e:
        print(f"Error converting JSON to CSV: {e}")
        return False


def compute_similarity_scores(csv_file_path, output_csv_path, google_api_key=None):
    """
    Compute similarity scores between original and inpainted image descriptions.
    Uses jasper model (dunzhang/stella_en_400M_v5) for embeddings.
    
    Args:
        csv_file_path (str): Path to input CSV file
        output_csv_path (str): Path to output CSV file with scores
        google_api_key (str): Google API key (not used when using jasper model, kept for backward compatibility)
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        import numpy as np
        from tqdm import tqdm
        from sentence_transformers import SentenceTransformer
        import torch
        
        # Initialize jasper model
        jasper_model = None
        def initialize_jasper_model():
            """Initialize the jasper SentenceTransformer model."""
            nonlocal jasper_model
            if jasper_model is None:
                print("Initializing jasper model (infgrad/jasper_en_vision_language_v1)...")
                jasper_model = SentenceTransformer("infgrad/jasper_en_vision_language_v1", trust_remote_code=True).cuda()
                print("Jasper model initialized successfully.")
            return jasper_model
        
        def get_embedding(text, model_type="jasper"):
            """
            Get embedding for a text using jasper model.
            
            Args:
                text (str): Text to get embedding for
                model_type (str): Type of model to use (default: "jasper")
            
            Returns:
                numpy.ndarray: Text embedding
            """
            if model_type == "jasper":
                # Initialize jasper model if not already done
                model_instance = initialize_jasper_model()
                # Convert text to list if it's not already
                if isinstance(text, str):
                    text = [text]
                embeddings = model_instance.encode(text)
                # If input was a single string, return single embedding
                if len(text) == 1:
                    return np.array(embeddings[0])
                else:
                    return np.array(embeddings)
            else:
                raise ValueError(f"Unsupported model_type: {model_type}")
        
        def scorer(ref, cand, model_type="jasper"):
            """
            Calculate cosine similarity between two embeddings.
            
            Args:
                ref (numpy.ndarray): Reference embedding
                cand (numpy.ndarray): Candidate embedding
                model_type (str): Type of model used
            
            Returns:
                float: Similarity score
            """
            if model_type == "jasper":
                # Convert to numpy arrays if they're lists
                if isinstance(ref, list):
                    ref = np.array(ref)
                if isinstance(cand, list):
                    cand = np.array(cand)
                score = ref.dot(cand) / (np.sqrt(np.sum(ref ** 2) * np.sum(cand ** 2)))
                return float(score)
            else:
                raise ValueError(f"Unsupported model_type: {model_type}")
        
        def find_representative_sentence(sentences, model_type="jasper"):
            """
            Find the most representative sentence from a list of sentences.
            
            Args:
                sentences (list): List of sentences
                model_type (str): Type of model to use
            
            Returns:
                tuple: (representative_sentence, representative_embedding)
            """
            if not sentences or len(sentences) == 0:
                return None, None
            
            embeddings = [np.array(get_embedding(sentence, model_type=model_type)) for sentence in sentences]
            similarity_matrix = np.zeros((len(sentences), len(sentences)))
            
            for i in range(len(sentences)):
                for j in range(len(sentences)):
                    if i != j:
                        similarity_matrix[i, j] = scorer(embeddings[i], embeddings[j], model_type=model_type)
            
            mean_similarities = similarity_matrix.mean(axis=1)
            best_idx = np.argmax(mean_similarities)
            return sentences[best_idx], embeddings[best_idx]
        
        def compute_representative_similarity(row, model_type="jasper"):
            """
            Compute similarity between representative sentences from two caption lists.
            
            Args:
                row (pandas.Series): Row containing 'Caption' and 'Original_Caption' lists
                model_type (str): Type of model to use
            
            Returns:
                float: Similarity score or None if computation fails
            """
            if not isinstance(row['Caption'], list) or not isinstance(row['Original_Caption'], list):
                return None
            
            rep_caption, rep_caption_emb = find_representative_sentence(row['Caption'], model_type=model_type)
            rep_original, rep_original_emb = find_representative_sentence(row['Original_Caption'], model_type=model_type)
            
            if rep_caption_emb is None or rep_original_emb is None:
                return None
            
            return scorer(rep_caption_emb, rep_original_emb, model_type=model_type)
        
        # Load and process CSV
        df = pd.read_csv(csv_file_path)
        df['Caption'] = df['Caption'].apply(eval)
        df['Original_Caption'] = df['Original_Caption'].apply(eval)
        
        # Apply similarity computation
        tqdm.pandas()
        df['representative_similarity_score'] = df.progress_apply(
            lambda row: compute_representative_similarity(row, model_type="jasper"), axis=1
        )
        
        # Save results
        df.to_csv(output_csv_path, index=False)
        print(f"Similarity scores computed using jasper model and saved to {output_csv_path}")
        return True
        
    except Exception as e:
        print(f"Error computing similarity scores: {e}")
        import traceback
        traceback.print_exc()
        return False


# Image extensions for resolving original image path from base name
_FINAL_MAP_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _resolve_image_path(folder, base_name):
    """Return path to image if it exists as .jpg or .png; otherwise None."""
    for ext in _FINAL_MAP_IMAGE_EXTENSIONS:
        path = os.path.join(folder, base_name + ext)
        if os.path.exists(path):
            return path
    return None


def _create_greyscale_map(saliency_map):
    """Normalize saliency map to 0-255 greyscale (whiter = higher value), return as RGB for saving."""
    greyscale_map = cv2.normalize(saliency_map, None, 0, 255, cv2.NORM_MINMAX)
    greyscale_map = greyscale_map.astype(np.uint8)
    return cv2.cvtColor(greyscale_map, cv2.COLOR_GRAY2RGB)


def generate_final_saliency_maps(images_folder, masks_folder, scored_csv_path, output_folder):
    """
    Generate final saliency/greyscale maps from for_vis masks and scored CSV.
    Combines masks per image weighted by (1 - representative_similarity_score), resizes to
    original image size, and saves greyscale maps as saliency_{image_base}.jpg in output_folder.

    Args:
        images_folder (str): Folder containing original images
        masks_folder (str): Folder containing masks (e.g. for_vis: pre-dilation, after dedup+grouping)
        scored_csv_path (str): CSV with columns img_fn, representative_similarity_score
        output_folder (str): Where to save saliency_*.jpg maps

    Returns:
        dict: {'generated': int, 'failed_rows': int, 'failed_outputs': int}
    """
    os.makedirs(output_folder, exist_ok=True)
    df = pd.read_csv(scored_csv_path)
    if "representative_similarity_score" not in df.columns:
        return {'generated': 0, 'failed_rows': len(df), 'failed_outputs': 0}

    saliency_maps = {}
    failed_rows = []
    for index, row in df.iterrows():
        mask_filename = row["img_fn"]
        if isinstance(mask_filename, str) and mask_filename.startswith("processed_"):
            mask_filename = mask_filename[len("processed_"):]
        score = row["representative_similarity_score"]
        if pd.isna(score):
            failed_rows.append((index, mask_filename, "missing score", None))
            continue
        # Mask naming: {image_stem}_{obj}_mask_{id}.png -> image base = first segment
        parts = str(mask_filename).split("_")
        image_base = parts[0] if parts else ""
        image_path = _resolve_image_path(images_folder, image_base)
        mask_path = os.path.join(masks_folder, mask_filename)
        if image_path is None:
            failed_rows.append((index, mask_filename, "image missing", os.path.join(images_folder, image_base)))
            continue
        if not os.path.exists(mask_path):
            failed_rows.append((index, mask_filename, "mask missing", mask_path))
            continue
        image = cv2.imread(image_path)
        if image is None:
            failed_rows.append((index, mask_filename, "image unreadable", image_path))
            continue
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            failed_rows.append((index, mask_filename, "mask unreadable", mask_path))
            continue
        if image_base not in saliency_maps:
            saliency_maps[image_base] = np.zeros_like(mask, dtype=np.float32)
        saliency_maps[image_base] = np.maximum(saliency_maps[image_base], mask.astype(np.float32) * (1 - float(score)))

    failed_outputs = []
    generated = 0
    for image_base, saliency_map in saliency_maps.items():
        image_path = _resolve_image_path(images_folder, image_base)
        output_path = os.path.join(output_folder, f"saliency_{image_base}.jpg")
        if image_path is None:
            failed_outputs.append((image_base, "image missing", os.path.join(images_folder, image_base)))
            continue
        image = cv2.imread(image_path)
        if image is None:
            failed_outputs.append((image_base, "image unreadable", image_path))
            continue
        target_height, target_width = image.shape[:2]
        resized_saliency = cv2.resize(saliency_map, (target_width, target_height), interpolation=cv2.INTER_AREA)
        greyscale_map = _create_greyscale_map(resized_saliency)
        if cv2.imwrite(output_path, cv2.cvtColor(greyscale_map, cv2.COLOR_RGB2BGR)):
            generated += 1
        else:
            failed_outputs.append((image_base, "write failed", output_path))

    if failed_rows:
        print(f"  Final map: {len(failed_rows)} row(s) could not contribute (missing image/mask/score).")
    if failed_outputs:
        print(f"  Final map: {len(failed_outputs)} output(s) failed to write.")
    return {'generated': generated, 'failed_rows': len(failed_rows), 'failed_outputs': len(failed_outputs)}


def complete_object_removal_pipeline(
    image_folder,
    output_base_dir,
    prompt_text="List the names of all objects in the scene, do NOT mention the objects that would be considered as background, each separated by a comma. Describe each object as specific as possible. The format MUST looks like: 'red car, blue car, man in black'. If you cannot identify any object, please write 'None'.",
    scene_prompt_text="Make your best guess of what might be happening in this scene in one sentence. Avoid mentioning objects that do not aid in understanding the context of the scene.",
    num_descriptions=3,
    num_namelists=3,
    google_api_key=None,
    cuda_device=1,
    box_threshold=0.3,
    text_threshold=0.25,
    overlap_threshold=0.5,
    mse_threshold=1e-2,
    kernel_size=(52, 52),
    inpainting_model="mat",
    remove_duplicates=True,
    apply_dilation=True,
    extract_images=True,
    apply_grouping=True
):
    """
    Complete object removal pipeline: captioning -> segmentation -> inpainting -> evaluation.
    
    Args:
        image_folder (str): Path to folder containing input images
        output_base_dir (str): Base directory for all outputs
        prompt_text (str): Prompt for object detection
        scene_prompt_text (str): Prompt for scene description
        num_descriptions (int): Number of descriptions per image
        google_api_key (str): Google API key for similarity scoring
        cuda_device (int): CUDA device to use
        box_threshold (float): Detection threshold
        text_threshold (float): Text matching threshold
        overlap_threshold (float): Overlap threshold for duplicate removal
        mse_threshold (float): MSE threshold for duplicate removal
        kernel_size (tuple): Dilation kernel size
        inpainting_model (str): Inpainting model to use
        remove_duplicates (bool): Whether to remove duplicate masks
        apply_dilation (bool): Whether to apply dilation
        extract_images (bool): Whether to extract images from subfolders
        apply_grouping (bool): Whether to apply grouping of masks in post-processing
    
    Returns:
        dict: Pipeline statistics and file paths
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cache_dir = os.path.join(output_base_dir, "Cache", timestamp)
    results_dir = os.path.join(output_base_dir, "Results", timestamp)
    
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    
    pipeline_stats = {
        'timestamp': timestamp,
        'input_images': 0,
        'object_descriptions': 0,
        'segmentation_results': {},
        'mask_processing': {},
        'inpainting_results': {},
        'evaluation_results': {},
        'file_paths': {}
    }
    
    print("="*80)
    print("COMPLETE OBJECT REMOVAL PIPELINE")
    print("="*80)
    print(f"Input folder: {image_folder}")
    print(f"Output base directory: {output_base_dir}")
    print(f"Timestamp: {timestamp}")
    print("="*80)
    
    # Step 1: Generate object descriptions (num_namelists per image)
    print("\nSTEP 1: Generating object descriptions...")
    object_json_path_raw = os.path.join(cache_dir, f"object_descriptions_raw_{timestamp}.jsonl")
    object_json_path = os.path.join(cache_dir, f"object_descriptions_{timestamp}.jsonl")

    try:
        object_result = vlm_QAs_to_json(
            input_folder_path=image_folder,
            output_json_path=object_json_path_raw,
            prompt_text=prompt_text,
            num_descriptions=num_namelists,
            model="gpt-4o",
            model_type="openai",
            temperature = 1.0
        )

        # Count input images
        input_files = [f for f in os.listdir(image_folder)
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]
        pipeline_stats['input_images'] = len(input_files)
        pipeline_stats['object_descriptions'] = len(object_result)
        pipeline_stats['file_paths']['object_descriptions_raw'] = object_json_path_raw

        print(f"✓ Generated object descriptions for {len(object_result)} images ({num_namelists} lists per image)")
    except Exception as e:
        print(f"✗ Error in object description generation: {e}")
        return pipeline_stats

    # Step 1b: Merge object name lists (GPT merge) and save final object JSON
    print("\nSTEP 1b: Merging object name lists...")
    try:
        client = OpenAI()
        for img_fn, entry in object_result.items():
            caption_list = entry.get("Caption", [])
            if len(caption_list) != num_namelists:
                print(f"Warning: {img_fn} has {len(caption_list)} captions (expected {num_namelists}). Merging anyway.")
            merged = merge_captions(client, caption_list, model="gpt-4o", max_tokens=500)
            merged = ensure_man_woman_in_caption(merged)
            entry["Caption"] = merged
            print(f"  Merged {img_fn}: {merged[:80]}{'...' if len(merged) > 80 else ''}")

        with open(object_json_path, "w") as f:
            for img_fn in object_result:
                entry = object_result[img_fn]
                # Segmentation expects Caption as a list; merged is a single string so wrap in list
                caption_val = entry["Caption"]
                f.write(json.dumps({
                    "img_id": entry["img_id"],
                    "img_fn": entry["img_fn"],
                    "Caption": [caption_val] if isinstance(caption_val, str) else caption_val
                }) + "\n")
        pipeline_stats['file_paths']['object_descriptions'] = object_json_path
        print(f"✓ Merged object descriptions saved to {object_json_path}")
    except Exception as e:
        print(f"✗ Error merging object descriptions: {e}")
        return pipeline_stats

    # Step 2: Perform segmentation (uses merged object JSON)
    print("\nSTEP 2: Performing object segmentation...")
    segmentation_output_dir = os.path.join(results_dir, "segmentation_results")

    try:
        segmentation_stats = process_json_to_segmentation(
            json_file_path=object_json_path,
            image_base_path=image_folder,
            output_dir=segmentation_output_dir,
            confidence_threshold = 0.4,
            cuda_device=cuda_device
        )

        pipeline_stats['segmentation_results'] = segmentation_stats
        pipeline_stats['file_paths']['segmentation_output'] = segmentation_output_dir

        print(f"✓ Segmentation completed: {segmentation_stats['total_objects']} objects detected")
    except Exception as e:
        print(f"✗ Error in segmentation: {e}")
        return pipeline_stats

    # Step 3: Post-process masks

    print("\nSTEP 3: Post-processing masks...")
    mask_dir = os.path.join(segmentation_output_dir, "mask")
    mask_processed_dir = os.path.join(results_dir, "mask_processed")
    
    try:
        mask_stats = process_masks_combined(
            input_dir=mask_dir,
            output_dir=mask_processed_dir,
            apply_grouping = apply_grouping,  
            remove_duplicates = remove_duplicates,
            overlap_threshold=overlap_threshold,
            mse_threshold=mse_threshold,
            kernel_size=kernel_size,
            apply_dilation=apply_dilation
        )
        
        pipeline_stats['mask_processing'] = mask_stats
        pipeline_stats['file_paths']['mask_processed'] = mask_processed_dir
        
        print(f"✓ Mask processing completed: {mask_stats['final_masks']} masks processed")
        
    except Exception as e:
        print(f"✗ Error in mask processing: {e}")
        return pipeline_stats
    

    
    # # Step 4: Perform inpainting
    print("\nSTEP 4: Performing inpainting...")
    inpainting_output_dir = os.path.join(results_dir, "inpainting_results")

    # hardcode the mask_processed_dir if needed
    
    try:
        inpainting_stats = run_inpainting_batch(
            image_folder=image_folder,
            mask_folder=mask_processed_dir,
            output_folder=inpainting_output_dir,
            model=inpainting_model,
            device="cuda",
            cuda_device=cuda_device,
            extract_images=extract_images
        )
        
        pipeline_stats['inpainting_results'] = inpainting_stats
        pipeline_stats['file_paths']['inpainting_output'] = inpainting_output_dir
        
        print(f"✓ Inpainting completed: {inpainting_stats['extracted_images']} images generated")
        
    except Exception as e:
        print(f"✗ Error in inpainting: {e}")
        return pipeline_stats
    
    # Step 5: Generate scene descriptions for original and inpainted images
    print("\nSTEP 5: Generating scene descriptions...")

    
    # Original image

    original_scene_json = os.path.join(cache_dir, f"original_scene_descriptions_{timestamp}.jsonl")
    try:
        original_result = vlm_QAs_to_json(
            # model_type = "ovis2.5",
            input_folder_path=image_folder,
            output_json_path=original_scene_json,
            prompt_text=scene_prompt_text,
            # model="gpt-4o",
            # model_type="openai",
            num_descriptions=num_descriptions,
        )
        pipeline_stats['file_paths']['original_scene_descriptions'] = original_scene_json
        print(f"✓ Generated scene descriptions for {len(original_result)} original images")
    except Exception as e:
        print(f"✗ Error generating original scene descriptions: {e}")
        return pipeline_stats
    
    # Inpainted images
    inpainted_scene_json = os.path.join(cache_dir, f"inpainted_scene_descriptions_{timestamp}.jsonl")
    try:
        inpainted_result = vlm_QAs_to_json(
            # model_type = "ovis2.5",
            input_folder_path=inpainting_output_dir,
            output_json_path=inpainted_scene_json,
            prompt_text=scene_prompt_text,
            # model="gpt-4o",
            # model_type="openai",
            num_descriptions=num_descriptions,
        )
        pipeline_stats['file_paths']['inpainted_scene_descriptions'] = inpainted_scene_json
        print(f"✓ Generated scene descriptions for {len(inpainted_result)} inpainted images")
    except Exception as e:
        print(f"✗ Error generating inpainted scene descriptions: {e}")
        return pipeline_stats
    
    # Step 6: Merge descriptions and convert to CSV
    print("\nSTEP 6: Merging descriptions and converting to CSV...")
    merged_csv_path = os.path.join(cache_dir, f"merged_descriptions_{timestamp}.csv")
    
    try:
        # Load original descriptions (file_a)
        with open(original_scene_json, 'r') as f:
            original_data = [json.loads(line) for line in f]
        
        # Load inpainted descriptions (file_b)
        with open(inpainted_scene_json, 'r') as f:
            inpainted_data = [json.loads(line) for line in f]
        
        # Create a mapping from original data: {base_name: Caption}
        caption_mapping = {}
        for entry in original_data:
            base_name = entry["img_fn"].split(".")[0]  # Extract base name without extension
            caption_mapping[base_name] = entry["Caption"]
        
        # Update inpainted data with the matching original captions
        for entry in inpainted_data:
            img_fn = entry["img_fn"]
            
            # Extract the base name pattern from img_fn (e.g., "1_1" from "result_scale20.0_seed30_1_1_Clear_plastic_water_bottle_mask_0.png")
            for base_name in caption_mapping.keys():
                if f"_{base_name}_" in img_fn or img_fn.endswith(f"_{base_name}.png"):
                    entry["Original_Caption"] = caption_mapping[base_name]
                    break  # Stop searching once a match is found
        
        # Create merged data for CSV
        merged_data = []
        for entry in inpainted_data:
            if "Original_Caption" in entry:  # Only include entries that have been matched
                merged_item = {
                    'img_fn': entry['img_fn'],
                    'Original_Caption': entry['Original_Caption'],
                    'Caption': entry['Caption']
                }
                merged_data.append(merged_item)
        
        # Save as CSV
        df = pd.DataFrame(merged_data)
        df.to_csv(merged_csv_path, index=False)
        pipeline_stats['file_paths']['merged_csv'] = merged_csv_path
        print(f"✓ Merged descriptions saved to {merged_csv_path}")
        print(f"  Matched {len(merged_data)} pairs out of {len(inpainted_data)} inpainted images")
        
    except Exception as e:
        print(f"✗ Error merging descriptions: {e}")
        return pipeline_stats
    
    # Step 7: Compute similarity scores (if API key provided)
    if google_api_key:
        print("\nSTEP 7: Computing similarity scores...")
        scored_csv_path = os.path.join(cache_dir, f"scored_descriptions_{timestamp}.csv")
        
        try:
            success = compute_similarity_scores(merged_csv_path, scored_csv_path, google_api_key)
            if success:
                pipeline_stats['file_paths']['scored_csv'] = scored_csv_path
                pipeline_stats['evaluation_results']['similarity_computed'] = True
                print(f"✓ Similarity scores computed and saved to {scored_csv_path}")
            else:
                pipeline_stats['evaluation_results']['similarity_computed'] = False
                print("✗ Failed to compute similarity scores")
        except Exception as e:
            print(f"✗ Error computing similarity scores: {e}")
            pipeline_stats['evaluation_results']['similarity_computed'] = False
    else:
        print("\nSTEP 7: Skipping similarity computation (no API key provided)")
        pipeline_stats['evaluation_results']['similarity_computed'] = False

    # Step 8: Generate final saliency maps (from for_vis masks + scored CSV)
    final_map_dir = os.path.join(results_dir, "final_map")
    for_vis_dir = os.path.join(mask_processed_dir, "for_vis")
    scored_csv_path = pipeline_stats.get('file_paths', {}).get('scored_csv')
    if scored_csv_path and os.path.isfile(scored_csv_path) and os.path.isdir(for_vis_dir):
        print("\nSTEP 8: Generating final saliency maps...")
        try:
            final_map_stats = generate_final_saliency_maps(
                images_folder=image_folder,
                masks_folder=for_vis_dir,
                scored_csv_path=scored_csv_path,
                output_folder=final_map_dir
            )
            pipeline_stats['file_paths']['final_map'] = final_map_dir
            pipeline_stats['evaluation_results']['final_map_generated'] = final_map_stats['generated']
            print(f"✓ Final maps saved: {final_map_stats['generated']} to {final_map_dir}")
        except Exception as e:
            print(f"✗ Error generating final maps: {e}")
            pipeline_stats['evaluation_results']['final_map_generated'] = 0
    else:
        if not scored_csv_path or not os.path.isfile(scored_csv_path):
            print("\nSTEP 8: Skipping final map (no scored CSV)")
        else:
            print("\nSTEP 8: Skipping final map (for_vis folder not found)")
        pipeline_stats['evaluation_results']['final_map_generated'] = 0

    print("\n" + "="*80)
    print("PIPELINE COMPLETE")
    print("="*80)
    print(f"Input images: {pipeline_stats['input_images']}")
    print(f"Objects detected: {pipeline_stats['segmentation_results'].get('total_objects', 0)}")
    print(f"Masks processed: {pipeline_stats['mask_processing'].get('final_masks', 0)}")
    print(f"Inpainted images: {pipeline_stats['inpainting_results'].get('extracted_images', 0)}")
    print(f"Similarity computed: {pipeline_stats['evaluation_results'].get('similarity_computed', False)}")
    print(f"Final maps generated: {pipeline_stats['evaluation_results'].get('final_map_generated', 0)}")
    print(f"Results directory: {results_dir}")
    print(f"Cache directory: {cache_dir}")
    print("="*80)
    
    return pipeline_stats


def example_usage():
    stats = complete_object_removal_pipeline(
        image_folder="../asset/test_img",
        output_base_dir="../output",
        prompt_text="List the names of all objects in the scene, do NOT mention the objects that would be considered as background (like sky, sea, ground), each separated by a comma. The name of the object should be short. The format MUST looks like: 'red car, blue car, man in black'. If you cannot identify any object, please write 'None'.",
        scene_prompt_text="Make your best guess of what might be happening in this scene in one sentence. Avoid mentioning objects that do not aid in understanding the context of the scene.",
        num_descriptions=5,
        num_namelists=2,
        google_api_key=os.environ.get("GOOGLE_API_KEY", "your-api-key-here"),
        cuda_device=0,
        box_threshold=0.3,
        text_threshold=0.25,
        overlap_threshold=0.5,
        mse_threshold=1e-2,
        kernel_size=(24, 24),
        inpainting_model="mat",
        remove_duplicates=True,
        apply_dilation=True,
        extract_images=True
    )
    
    return stats


if __name__ == "__main__":
    example_usage() 