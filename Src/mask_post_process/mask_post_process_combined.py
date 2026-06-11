import os
import cv2
import numpy as np
from collections import defaultdict


def _parse_mask_name_and_index(filename):
    """
    Parse mask filename into mask name and index.
    E.g. 'Image20260212212425_clothes_mask_3.png' -> ('Image20260212212425_clothes_mask', 3)
    If the last underscore-separated part (before extension) is numeric, it's the index.
    """
    base, ext = os.path.splitext(filename)
    parts = base.split('_')
    if len(parts) >= 2 and parts[-1].isdigit():
        index = int(parts[-1])
        mask_name = '_'.join(parts[:-1])
        return mask_name, index
    return base, 0


# Max dimension for fast distance check (avoids huge dilation kernels on large masks)
_GROUPING_CHECK_MAX_DIM = 512
# Cap dilation radius so kernel size stays bounded (avoids 2*radius+1 getting huge)
_GROUPING_MAX_DILATE_RADIUS = 50


def _masks_are_close(mask_a, mask_b, proximity_iou_threshold, max_distance_pixels):
    """
    True if two masks overlap (IoU >= threshold) or are within max_distance_pixels of each other.
    Distance check is done at reduced resolution for speed; radius is scaled and capped.
    """
    if mask_a.shape != mask_b.shape:
        h, w = max(mask_a.shape[0], mask_b.shape[0]), max(mask_a.shape[1], mask_b.shape[1])
        mask_a = cv2.resize(mask_a, (w, h))
        mask_b = cv2.resize(mask_b, (w, h))
    a = (mask_a > 0).astype(np.uint8)
    b = (mask_b > 0).astype(np.uint8)
    # Overlap: IoU (at full res would be ideal; we use current a,b which may be large)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    iou = (inter / union) if union > 0 else 0.0
    if iou >= proximity_iou_threshold:
        return True
    # Distance: run at reduced resolution so dilation is fast
    H, W = a.shape[0], a.shape[1]
    scale = min(1.0, _GROUPING_CHECK_MAX_DIM / max(H, W, 1))
    if scale < 1.0:
        new_w = max(1, int(W * scale))
        new_h = max(1, int(H * scale))
        a = cv2.resize(a, (new_w, new_h))
        b = cv2.resize(b, (new_w, new_h))
        r = max(1, min(_GROUPING_MAX_DILATE_RADIUS, int(max_distance_pixels * scale)))
    else:
        r = max(1, min(_GROUPING_MAX_DILATE_RADIUS, int(max_distance_pixels)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    a_dilated = cv2.dilate(a, kernel)
    if np.logical_and(a_dilated, b).any():
        return True
    b_dilated = cv2.dilate(b, kernel)
    if np.logical_and(b_dilated, a).any():
        return True
    return False


def grouping_masks(folder_path, proximity_iou_threshold=0.05, max_distance_pixels=30):
    """
    For masks sharing the same mask name, group those that are close enough (by overlap OR by
    distance). Each group is merged into a single new mask image; the original individual
    masks are removed.

    Two masks are grouped if they overlap (IoU >= proximity_iou_threshold) or if they are
    within max_distance_pixels of each other (distance check uses dilation).

    Args:
        folder_path (str): Path to the folder containing mask files
        proximity_iou_threshold (float): IoU threshold above which two masks are grouped (default: 0.05)
        max_distance_pixels (float): Max pixel distance for "close" when masks do not overlap (default: 30)

    Returns:
        list: List of (removed_filename, new_merged_filename) for each removed file
    """
    image_files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    by_mask_name = defaultdict(list)
    for f in image_files:
        mask_name, index = _parse_mask_name_and_index(f)
        by_mask_name[mask_name].append((f, index))
    for mask_name in by_mask_name:
        by_mask_name[mask_name].sort(key=lambda x: x[1])

    def load_mask(path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        _, binary = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)
        return binary

    merged_records = []
    ext = ".png"

    groups_to_process = [(name, lst) for name, lst in by_mask_name.items() if len(lst) >= 2]
    if not groups_to_process:
        print("Grouping: no mask-name groups with 2+ masks; skipping.")
        return merged_records
    print(f"Grouping: {len(groups_to_process)} mask-name group(s) with 2+ masks to check.")
    for grp_idx, (mask_name, file_list) in enumerate(groups_to_process):
        paths = [os.path.join(folder_path, f) for f, _ in file_list]
        masks_full = [load_mask(p) for p in paths]
        valid = [(f, idx, m) for (f, idx), m in zip(file_list, masks_full) if m is not None]
        if len(valid) < 2:
            continue
        n = len(valid)
        num_pairs = n * (n - 1) // 2
        print(f"Grouping: mask name '{mask_name}' — {n} masks, {num_pairs} pairwise checks...")
        parent = list(range(n))

        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]

        def unite(i, j):
            pi, pj = find(i), find(j)
            if pi != pj:
                parent[max(pi, pj)] = min(pi, pj)

        pair_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                if _masks_are_close(
                    valid[i][2], valid[j][2],
                    proximity_iou_threshold, max_distance_pixels
                ):
                    unite(i, j)
                pair_count += 1
                if pair_count % 100 == 0 and num_pairs > 100:
                    print(f"  ... compared {pair_count}/{num_pairs} pairs")

        components = defaultdict(list)
        for i in range(n):
            components[find(i)].append(i)

        for comp_idx, members in enumerate(components.values()):
            if len(members) <= 1:
                continue
            # Merge all in this component into one mask at full resolution
            base_shape = valid[members[0]][2].shape
            merged = np.zeros(base_shape, dtype=np.uint8)
            for i in members:
                m = valid[i][2]
                if m.shape != merged.shape:
                    m = cv2.resize(m, (merged.shape[1], merged.shape[0]))
                merged = np.maximum(merged, m)
            # New filename: mask_name_merged.png or mask_name_merged_1.png, _merged_2.png, ...
            if len(components) == 1:
                new_name = f"{mask_name}_merged{ext}"
            else:
                new_name = f"{mask_name}_merged_{comp_idx + 1}{ext}"
            new_path = os.path.join(folder_path, new_name)
            cv2.imwrite(new_path, merged)
            for i in members:
                fname = valid[i][0]
                removed_path = os.path.join(folder_path, fname)
                os.remove(removed_path)
                merged_records.append((fname, new_name))
                print(f"Grouping: removed {fname}, group saved as {new_name} (mask name '{mask_name}')")

    print(f"Grouping complete. Created {len(set(r[1] for r in merged_records))} new mask(s), removed {len(merged_records)} individual mask(s).")
    return merged_records


def remove_duplicate_masks(folder_path, overlap_threshold=0.5, mse_threshold=1e-2):
    """
    Remove duplicate masks based on overlap ratio and MSE similarity.
    
    Args:
        folder_path (str): Path to the folder containing mask files
        overlap_threshold (float): Threshold for overlap ratio (default: 0.5)
        mse_threshold (float): Threshold for MSE similarity (default: 1e-2)
    
    Returns:
        list: List of removed mask pairs (duplicate, original)
    """
    
    # List all image files in the folder
    image_files = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    
    # Organize masks by prefix (e.g., "1_1")
    # mask_groups = defaultdict(list)
    # for file in image_files:
    #     prefix = '_'.join(file.split('_')[:2])  # Extract the first two components as the prefix
    #     mask_groups[prefix].append(file)

     # Organize masks by prefix (e.g., "1")
    mask_groups = defaultdict(list)
    for file in image_files:
        prefix = '_'.join(file.split('_')[:1])  # Extract the first component as the prefix
        mask_groups[prefix].append(file)
    
    # Function to read and preprocess images
    def load_image(filepath):
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (256, 256))  # Standardize size for comparison
        return img
    
    # Function to compute Mean Squared Error (MSE)
    def mse(imageA, imageB):
        return np.mean((imageA - imageB) ** 2)
    
    # Function to compute the overlap ratio between two masks
    def overlap_ratio(maskA, maskB):
        intersection = np.logical_and(maskA > 0, maskB > 0).sum()
        union = np.logical_or(maskA > 0, maskB > 0).sum()
        return intersection / union if union > 0 else 0
    
    # Store removed masks
    removed_masks = []
    
    print(f"Processing {len(mask_groups)} mask groups for duplicate removal...")
    
    for prefix, masks in mask_groups.items():
        unique_masks = {}
        
        for file1 in masks:
            path1 = os.path.join(folder_path, file1)
            img1 = load_image(path1)
            
            is_duplicate = False
            for key_file, key_img in unique_masks.items():
                overlap = overlap_ratio(img1, key_img)
                error = mse(img1, key_img)
                
                # Remove only if overlap is significant and MSE is low
                if overlap > overlap_threshold and error < mse_threshold:
                    is_duplicate = True
                    removed_masks.append((file1, key_file))
                    os.remove(path1)
                    print(f"Removed duplicate mask: {file1}, which is similar to {key_file}")
                    break
            
            if not is_duplicate:
                unique_masks[file1] = img1
    
    print(f"Duplicate removal complete. Removed {len(removed_masks)} duplicate masks.")
    return removed_masks


def process_masks_with_dilation(input_dir, output_dir, kernel_size=(52, 52)):
    """
    Process masks with dilation and hole filling.
    
    Args:
        input_dir (str): Input directory containing mask files
        output_dir (str): Output directory for processed masks
        kernel_size (tuple): Kernel size for dilation (default: (52, 52))
    
    Returns:
        int: Number of processed masks
    """
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Define kernel size for dilation
    kernel = np.ones(kernel_size, np.uint8)
    
    processed_count = 0
    
    print(f"Processing masks in {input_dir}...")
    
    # Process each mask file in the input directory
    for filename in os.listdir(input_dir):
        if filename.endswith('.png') or filename.endswith('.jpg'):
            # Replace ' with - in filename
            sanitized_filename = filename.replace("'", "-")
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, f'processed_{sanitized_filename}')
            
            # Read mask
            mask = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"Skipping {filename}, unable to read file.")
                continue
            
            # Ensure binary mask
            _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            
            # Fill internal holes
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            filled_mask = np.zeros_like(binary_mask)
            cv2.drawContours(filled_mask, contours, -1, 255, thickness=cv2.FILLED)
            
            # Expand boundary (dilate mask)
            expanded_mask = cv2.dilate(filled_mask, kernel, iterations=1)
            
            # Save processed mask
            cv2.imwrite(output_path, expanded_mask)
            processed_count += 1
            print(f"Processed and saved: {output_path}")
    
    print(f"Mask processing complete. Processed {processed_count} masks.")
    return processed_count


def process_masks_combined(
    input_dir,
    output_dir,
    temp_dir=None,
    overlap_threshold=0.5,
    mse_threshold=1e-2,
    kernel_size=(52, 52),
    remove_duplicates=True,
    apply_grouping=True,
    proximity_iou_threshold=0.05,
    max_distance_pixels=30,
    apply_dilation=True
):
    """
    Combined mask post-processing order:
    1. Remove duplicate masks (in-place in input_dir)
    2. Grouping — merge close masks under the same mask name (in-place in input_dir)
    3. Save current masks to output_dir/for_vis (before dilation)
    4. Apply dilation and hole filling → save final results to output_dir
    
    Args:
        input_dir (str): Input directory containing mask files
        output_dir (str): Output directory for final processed masks; for_vis subfolder holds pre-dilation masks
        temp_dir (str, optional): Temporary directory for intermediate results. If None, uses input_dir
        overlap_threshold (float): Threshold for overlap ratio in duplicate detection (default: 0.5)
        mse_threshold (float): Threshold for MSE similarity in duplicate detection (default: 1e-2)
        kernel_size (tuple): Kernel size for dilation (default: (52, 52))
        remove_duplicates (bool): Whether to remove duplicate masks (default: True)
        apply_grouping (bool): Whether to group close masks (same name) into new merged images (default: False)
        proximity_iou_threshold (float): IoU threshold for grouping overlapping masks (default: 0.05)
        max_distance_pixels (float): Max pixel distance to group non-overlapping masks (default: 30)
        apply_dilation (bool): Whether to apply dilation and hole filling (default: True)
    
    Returns:
        dict: Processing statistics
    """
    import shutil

    # Set up directories
    if temp_dir is None:
        temp_dir = input_dir

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    stats = {
        'input_masks': 0,
        'duplicates_removed': 0,
        'grouping_merged': 0,
        'for_vis_masks': 0,
        'masks_processed': 0,
        'final_masks': 0
    }

    print("="*60)
    print("COMBINED MASK POST-PROCESSING")
    print("="*60)

    # Count input masks
    input_files = [f for f in os.listdir(input_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    stats['input_masks'] = len(input_files)
    print(f"Found {stats['input_masks']} input masks")

    # Step 1: Remove duplicate masks (in-place in input_dir)
    if remove_duplicates:
        print("\nStep 1: Removing duplicate masks...")
        removed_pairs = remove_duplicate_masks(input_dir, overlap_threshold, mse_threshold)
        stats['duplicates_removed'] = len(removed_pairs)
        remaining_files = [f for f in os.listdir(input_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        print(f"Remaining masks after duplicate removal: {len(remaining_files)}")
    else:
        print("\nStep 1: Skipping duplicate removal")

    # Step 2: Grouping — merge close masks under the same mask name (in-place in input_dir)
    if apply_grouping:
        print("\nStep 2: Grouping close masks (same mask name)...")
        merged_pairs = grouping_masks(
            input_dir,
            proximity_iou_threshold=proximity_iou_threshold,
            max_distance_pixels=max_distance_pixels,
        )
        stats['grouping_merged'] = len(merged_pairs)
        print(f"Remaining masks after grouping: {len([f for f in os.listdir(input_dir) if f.endswith(('.png', '.jpg', '.jpeg', '.bmp'))])}")
    else:
        print("\nStep 2: Skipping grouping")

    # Step 3: Save masks to for_vis (after dedup + grouping, before dilation)
    for_vis_dir = os.path.join(output_dir, "for_vis")
    os.makedirs(for_vis_dir, exist_ok=True)
    vis_count = 0
    for filename in os.listdir(input_dir):
        if filename.endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            src = os.path.join(input_dir, filename)
            dst = os.path.join(for_vis_dir, filename.replace("'", "-"))
            shutil.copy2(src, dst)
            vis_count += 1
    stats['for_vis_masks'] = vis_count
    print(f"\nStep 3: Saved {vis_count} masks to {for_vis_dir} (pre-dilation, for visualization)")

    # Step 4: Apply dilation and hole filling → save final results to output_dir
    if apply_dilation:
        print("\nStep 4: Applying dilation and hole filling...")
        processed_count = process_masks_with_dilation(input_dir, output_dir, kernel_size)
        stats['masks_processed'] = processed_count
        stats['final_masks'] = processed_count
    else:
        print("\nStep 4: Skipping dilation processing")
        for filename in os.listdir(input_dir):
            if filename.endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                sanitized_filename = filename.replace("'", "_")
                src = os.path.join(input_dir, filename)
                dst = os.path.join(output_dir, sanitized_filename)
                shutil.copy2(src, dst)
                stats['final_masks'] += 1

    # Print final statistics
    print("\n" + "="*60)
    print("PROCESSING COMPLETE")
    print("="*60)
    print(f"Input masks: {stats['input_masks']}")
    print(f"Duplicates removed: {stats['duplicates_removed']}")
    print(f"Grouping merged: {stats['grouping_merged']}")
    print(f"Masks saved to for_vis (pre-dilation): {stats['for_vis_masks']}")
    print(f"Masks processed (dilation): {stats['masks_processed']}")
    print(f"Final masks: {stats['final_masks']}")
    print(f"Output directory: {output_dir}")
    print(f"For-vis directory: {for_vis_dir}")
    print("="*60)

    return stats


def example_usage():
    """Example of how to use the combined mask processing function."""
    
    # Example usage
    stats = process_masks_combined(
        input_dir="/path/to/Results/YYYYMMDD_HHMMSS/segmentation_results/mask",
        output_dir="/path/to/Results/YYYYMMDD_HHMMSS/mask_processed",
        overlap_threshold=0.5,
        mse_threshold=1e-2,
        kernel_size=(52, 52),
        remove_duplicates=True,
        apply_grouping=False,
        proximity_iou_threshold=0.05,
        max_distance_pixels=30,
        apply_dilation=True
    )
    
    return stats


if __name__ == "__main__":
    # Example usage
    example_usage() 