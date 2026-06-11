import os
import subprocess
import glob
import shutil


def run_inpainting_batch(
    image_folder,
    mask_folder,
    output_folder,
    temp_output_folder=None,
    model="mat",
    device="cuda",
    cuda_device=1,
    image_extensions=None,
    extract_images=True
):
    """
    Run batch inpainting on images using masks and extract the resulting images.
    
    Args:
        image_folder (str): Path to folder containing original images
        mask_folder (str): Path to folder containing mask files
        output_folder (str): Path to folder for extracted final images
        temp_output_folder (str, optional): Temporary folder for inpainting results. If None, creates one
        model (str): Inpainting model to use (default: "mat")
        device (str): Device to use for processing (default: "cuda")
        cuda_device (int): CUDA device number (default: 1)
        image_extensions (list, optional): List of image extensions to process. If None, uses default
        extract_images (bool): Whether to extract images from subfolders (default: True)
    
    Returns:
        dict: Processing statistics
    """
    
    # Set up CUDA device
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    
    # Set up directories
    if temp_output_folder is None:
        temp_output_folder = os.path.join(output_folder, "temp_inpainting_results")
    
    os.makedirs(temp_output_folder, exist_ok=True)
    os.makedirs(output_folder, exist_ok=True)
    
    # Default image extensions
    if image_extensions is None:
        image_extensions = ["jpg", "jpeg", "png", "bmp", "JPG", "JPEG"]
    
    # Statistics
    stats = {
        'total_images': 0,
        'total_masks': 0,
        'processed_pairs': 0,
        'failed_pairs': 0,
        'extracted_images': 0
    }
    
    print("="*60)
    print("BATCH INPAINTING PROCESSING")
    print("="*60)
    print(f"Image folder: {image_folder}")
    print(f"Mask folder: {mask_folder}")
    print(f"Output folder: {output_folder}")
    print(f"Model: {model}")
    print(f"Device: {device}")
    print(f"CUDA device: {cuda_device}")
    print("="*60)
    
    # Step 1: Collect image files
    print("\nStep 1: Collecting image files...")
    image_files = {}
    for ext in image_extensions:
        for img in glob.glob(os.path.join(image_folder, f"*.{ext}")):
            base_name = os.path.splitext(os.path.basename(img))[0]
            image_files[base_name] = img
    
    stats['total_images'] = len(image_files)
    print(f"Found {stats['total_images']} images")
    
    # Step 2: Collect and group mask files
    print("\nStep 2: Collecting and grouping mask files...")
    mask_files = glob.glob(os.path.join(mask_folder, "*.png"))
    stats['total_masks'] = len(mask_files)
    print(f"Found {stats['total_masks']} mask files")
    
    # Group masks by their corresponding image
    mask_dict = {}
    for mask in mask_files:
        base_name = os.path.basename(mask)
        
        # Find the position of "_mask_" in the filename
        mask_pos = base_name.find("_mask_")
        if mask_pos != -1:
            # Extract the base name (everything between "processed_" and the first underscore after the identifier)
            if base_name.startswith("processed_"):
                full_name = base_name[10:mask_pos]  # Skip "processed_" (10 characters)
            else:
                full_name = base_name[:mask_pos]
            
            # Split by underscore and take the first part for image25 or first two parts for BY/NH/SH
            parts = full_name.split("_")
            if parts[0].startswith("image"):
                image_base_name = parts[0]  # For cases like "image25"
            else:
                image_base_name = parts[0]  # Default case
            
            if image_base_name in image_files:
                mask_dict.setdefault(image_files[image_base_name], []).append(mask)
    
    print(f"Grouped {len(mask_dict)} image-mask pairs")
    
    # Step 3: Run inpainting for each image-mask pair
    print("\nStep 3: Running inpainting...")
    for image_path, masks in mask_dict.items():
        print(f"Processing image: {os.path.basename(image_path)}")
        for mask_path in masks:
            try:
                mask_name = os.path.basename(mask_path)
                output_path = os.path.join(temp_output_folder, mask_name)
                
                command = f"iopaint run --model={model} --device={device} --image={image_path} --mask={mask_path} --output={output_path}"
                print(f"  Running: {os.path.basename(mask_path)}")
                
                result = subprocess.run(command, shell=True, capture_output=True, text=True)
                
                if result.returncode == 0:
                    stats['processed_pairs'] += 1
                    print(f"    ✓ Success")
                else:
                    stats['failed_pairs'] += 1
                    print(f"    ✗ Failed: {result.stderr}")
                    
            except Exception as e:
                stats['failed_pairs'] += 1
                print(f"    ✗ Error: {e}")
    
    # Step 4: Extract images from subfolders
    if extract_images:
        print("\nStep 4: Extracting images from subfolders...")
        extracted_count = extract_images_from_subfolders(temp_output_folder, output_folder)
        stats['extracted_images'] = extracted_count
        print(f"Extracted {extracted_count} images")
    
    # Print final statistics
    print("\n" + "="*60)
    print("PROCESSING COMPLETE")
    print("="*60)
    print(f"Total images: {stats['total_images']}")
    print(f"Total masks: {stats['total_masks']}")
    print(f"Processed pairs: {stats['processed_pairs']}")
    print(f"Failed pairs: {stats['failed_pairs']}")
    print(f"Extracted images: {stats['extracted_images']}")
    print(f"Final output: {output_folder}")
    print("="*60)
    
    return stats


def extract_images_from_subfolders(main_folder, output_folder):
    """
    Extract images from subfolders and copy them to the output folder.
    
    Args:
        main_folder (str): Path to folder containing subfolders with images
        output_folder (str): Path to output folder for extracted images
    
    Returns:
        int: Number of extracted images
    """
    
    # Ensure output folder exists
    os.makedirs(output_folder, exist_ok=True)
    
    extracted_count = 0
    
    # Iterate over subfolders
    for subfolder in os.listdir(main_folder):
        subfolder_path = os.path.join(main_folder, subfolder)
        
        if os.path.isdir(subfolder_path):
            # Get image file inside the subfolder
            image_files = [f for f in os.listdir(subfolder_path) 
                          if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            
            if image_files:
                image_path = os.path.join(subfolder_path, image_files[0])
                new_image_path = os.path.join(output_folder, subfolder)
                
                # Copy and rename image
                shutil.copy(image_path, new_image_path)
                extracted_count += 1
                print(f"  Extracted: {subfolder}")
    
    return extracted_count


def run_inpainting_single(
    image_path,
    mask_path,
    output_path,
    model="mat",
    device="cuda",
    cuda_device=1
):
    """
    Run inpainting on a single image-mask pair.
    
    Args:
        image_path (str): Path to input image
        mask_path (str): Path to mask file
        output_path (str): Path for output image
        model (str): Inpainting model to use (default: "mat")
        device (str): Device to use for processing (default: "cuda")
        cuda_device (int): CUDA device number (default: 1)
    
    Returns:
        bool: True if successful, False otherwise
    """
    
    # Set up CUDA device
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    command = f"iopaint run --model={model} --device={device} --image={image_path} --mask={mask_path} --output={output_path}"
    print(f"Running: {command}")
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print("✓ Inpainting successful")
            return True
        else:
            print(f"✗ Inpainting failed: {result.stderr}")
            return False
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def example_usage():
    """Example of how to use the inpainting utilities."""
    
    # Example 1: Batch processing
    stats = run_inpainting_batch(
        image_folder="/path/to/input/images",
        mask_folder="/path/to/Results/YYYYMMDD_HHMMSS/mask_processed",
        output_folder="/path/to/Results/YYYYMMDD_HHMMSS/inpainting_results",
        model="mat",
        device="cuda",
        cuda_device=1,
        extract_images=True
    )
    
    # Example 2: Single image processing
    # success = run_inpainting_single(
    #     image_path="/path/to/image.jpg",
    #     mask_path="/path/to/mask.png",
    #     output_path="/path/to/output.png",
    #     model="mat",
    #     device="cuda",
    #     cuda_device=1
    # )
    
    return stats


if __name__ == "__main__":
    # Example usage
    example_usage() 