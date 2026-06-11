import datetime
import os
from natsort import natsorted
from openai import OpenAI
import base64
import jsonlines
import time
import signal
import torch
from PIL import Image
from transformers import AutoModelForCausalLM


def encode_image(image_path):
    """Encode image to base64 string for API transmission."""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')


def get_valid_response(client, allmess, model="chatgpt-4o-latest", max_tokens=300, temperature=0, top_p=1.0, seed=42):
    """Get a valid response from GPT-4o, retrying if response is 'None'."""
    while True:
        response = client.chat.completions.create(
            model=model,
            messages=allmess,
            max_completion_tokens=max_tokens,
            temperature = temperature,
            top_p=top_p,
            seed=seed
        )
        caption = response.choices[0].message.content
        # print(f"Response: {caption}")
        if caption:
            return caption


def merge_captions(client, caption_list, model="gpt-4o", max_tokens=500):
    """
    Send multiple object-name lists to GPT and ask it to merge them into one, removing duplicates.
    Objects that refer to the same thing should be considered duplicates even if worded slightly
    differently. Keeps the most descriptive version when there are duplicates.

    Args:
        client: OpenAI client instance
        caption_list: List of strings, each a comma-separated object list (e.g. from num_namelists)
        model: Model name for chat completion
        max_tokens: Max tokens for response

    Returns:
        str: Single comma-separated merged list of object names, or "None" if no valid objects.
    """
    if not caption_list:
        return "None"
    if len(caption_list) == 1:
        return caption_list[0].strip() if caption_list[0] else "None"

    list_lines = "\n".join([f"List {i+1}: {cap}" for i, cap in enumerate(caption_list)])
    prompt = f"""I have {len(caption_list)} lists of object names from the same image. Please merge them into one list, removing duplicates.
Objects that refer to the same thing should be considered duplicates even if worded slightly differently (e.g., "man in black" and "person in black" are duplicates).
Keep the most descriptive version when there are duplicates. If the object name contains two entries (e.g., "man with umbrella"), split them into two separate objects ("man with umbrella" and "umbrella").

{list_lines}

Please return the merged list as a comma-separated string in the same format as the input. For example: 'red car, blue car, man in black'.
If all lists contain "None" or no valid objects, return "None". You should ONLY return the list of object names, NO other text."""

    messages = [{"role": "user", "content": prompt}]
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        max_completion_tokens=max_tokens,
    )
    merged_caption = response.choices[0].message.content.strip()
    return merged_caption


def get_ovis2_caption(model, text_tokenizer, visual_tokenizer, image_path, prompt_text, 
                     temperature=1.0, top_k=20, top_p=1.0, max_new_tokens=1024, max_partition=9):
    """Generate caption using Ovis2 model."""
    # Load image
    images = [Image.open(image_path)]
    
    # Format query
    query = f'<image>\n{prompt_text}'
    
    # Format conversation
    prompt, input_ids, pixel_values = model.preprocess_inputs(
        query, images, max_partition=max_partition
    )
    attention_mask = torch.ne(input_ids, text_tokenizer.pad_token_id)
    input_ids = input_ids.unsqueeze(0).to(device=model.device)
    attention_mask = attention_mask.unsqueeze(0).to(device=model.device)
    if pixel_values is not None:
        pixel_values = pixel_values.to(dtype=visual_tokenizer.dtype, 
                                     device=visual_tokenizer.device)
    pixel_values = [pixel_values]

    with torch.inference_mode():
        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            repetition_penalty=None,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=text_tokenizer.pad_token_id,
            use_cache=True,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p
        )
        output_ids = model.generate(
            input_ids, 
            pixel_values=pixel_values, 
            attention_mask=attention_mask, 
            **gen_kwargs
        )[0]
        
        output = text_tokenizer.decode(output_ids, skip_special_tokens=True)
        return output


def get_ovis2_5_caption(model, image_path, prompt_text, max_new_tokens=1024):
    """Generate caption using Ovis 2.5 model with enable_thinking=False."""
    image = Image.open(image_path)
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": prompt_text},
        ],
    }]
    input_ids, pixel_values, grid_thws = model.preprocess_inputs(
        messages=messages,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    input_ids = input_ids.cuda()
    pixel_values = pixel_values.cuda() if pixel_values is not None else None
    grid_thws = grid_thws.cuda() if grid_thws is not None else None

    outputs = model.generate(
        inputs=input_ids,
        pixel_values=pixel_values,
        grid_thws=grid_thws,
        enable_thinking=False,
        max_new_tokens=max_new_tokens,
    )
    return model.text_tokenizer.decode(outputs[0], skip_special_tokens=True)


def vlm_QAs_to_json(
    input_folder_path,
    output_json_path=None,
    num_descriptions=3,
    prompt_text="List the names of all objects in the scene, do NOT mention the objects that would be considered as background, each separated by a comma. Describe each object as specific as possible. The format MUST looks like: 'red car, blue car, man in black'. If you cannot identify any object, please write 'None'.",
    model_type="ovis2",
    model="chatgpt-4o-latest",
    max_tokens=300,
    api_key=None,
    temperature=1.0,
    seed=42,
    top_k=20,
    top_p=1.0,
    max_new_tokens=1024,
    max_partition=9
):
    """
    Process images in a folder to generate JSON descriptions using either OpenAI GPT-4o or Ovis2 model.
    
    Args:
        input_folder_path (str): Path to the folder containing images
        output_json_path (str, optional): Path for output JSON file. If None, uses default naming
        num_descriptions (int): Number of descriptions to generate per image (default: 3)
        prompt_text (str): The prompt to send to the model for object detection
        model_type (str): Model type to use - "openai", "ovis2", or "ovis2.5" (default: "ovis2")
        model (str): GPT model to use when model_type="openai" (default: "chatgpt-4o-latest")
        max_tokens (int): Maximum tokens for OpenAI response (default: 300)
        api_key (str, optional): OpenAI API key. If None, uses environment variable
        temperature (float): Temperature for generation. Use 0 for deterministic results (default: 1.0)
        seed (int): Random seed for OpenAI API calls. Use fixed value for deterministic results (default: 42)
        top_k (int): Top-k sampling parameter for Ovis2 (default: 20)
        top_p (float): Top-p sampling parameter for Ovis2 (default: 1.0)
        max_new_tokens (int): Maximum new tokens for Ovis2 (default: 1024)
        max_partition (int): Maximum partition for Ovis2 processing (default: 9)
    
    Returns:
        dict: Dictionary containing all processed image data
    """
    
    # Initialize model based on model_type
    if model_type == "openai":
        # Initialize OpenAI client
        if api_key:
            client = OpenAI(api_key=api_key)
        else:
            client = OpenAI()
        ovis2_model = None
        text_tokenizer = None
        visual_tokenizer = None
    elif model_type == "ovis2":
        # Initialize Ovis2 model
        print("Loading Ovis2 model...")
        ovis2_model = AutoModelForCausalLM.from_pretrained("AIDC-AI/Ovis2-8B",
                                                          torch_dtype=torch.bfloat16,
                                                          multimodal_max_length=32768,
                                                          trust_remote_code=True).cuda()
        text_tokenizer = ovis2_model.get_text_tokenizer()
        visual_tokenizer = ovis2_model.get_visual_tokenizer()
        client = None
        print("Ovis2 model loaded successfully")
    elif model_type == "ovis2.5":
        # Initialize Ovis 2.5 model (enable_thinking=False)
        print("Loading Ovis 2.5 model...")
        ovis2_model = AutoModelForCausalLM.from_pretrained("AIDC-AI/Ovis2.5-9B",
                                                          torch_dtype=torch.bfloat16,
                                                          trust_remote_code=True).cuda()
        text_tokenizer = None
        visual_tokenizer = None
        client = None
        print("Ovis 2.5 model loaded successfully")
    else:
        raise ValueError(f"Unsupported model_type: {model_type}. Must be 'openai', 'ovis2', or 'ovis2.5'")
    
    # Initialize data structures
    all_items = {}
    image_paths = []
    prompts = []
    
    # Setup log file for skipped images
    current_date = datetime.datetime.now().strftime("%Y%m%d")
    log_file_path = f'logs/skipped_images_{current_date}.log'
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
    
    # Get all image files from the folder
    j = 0
    for file in natsorted(os.listdir(input_folder_path)):
        if file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
            item = {}
            item['img_id'] = 'val-' + str(j)
            item['img_fn'] = file
            item['Caption'] = []
            all_items[file] = item
            
            # Add image path and prompt for each description
            for i in range(num_descriptions):
                image_paths.append(os.path.join(input_folder_path, file))
                prompts.append(prompt_text)
            
            j += 1
    
    print(f"Found {len(all_items)} images to process")
    print(f"Generating {num_descriptions} descriptions per image")
    
    # Process each image
    for i, (path, prompt) in enumerate(zip(image_paths, prompts)):
        name = path.split("/")[-1]
        
        try:
            # Generate caption based on model type
            if model_type == "openai":
                # Prepare message for GPT-4o
                allmess = []
                img_type = path.split('.')[-1]
                
                img = encode_image(path)
                allmess.append({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/{img_type};base64,{img}"}
                        },
                    ],
                })
                
                # Get response from GPT-4o
                caption = get_valid_response(client, allmess, model, max_tokens, temperature, top_p=top_p, seed=seed)
                
            elif model_type == "ovis2":
                # Get response from Ovis2
                caption = get_ovis2_caption(
                    ovis2_model, text_tokenizer, visual_tokenizer, 
                    path, prompt, temperature, top_k, top_p, max_new_tokens, max_partition
                )
            elif model_type == "ovis2.5":
                # Get response from Ovis 2.5 (enable_thinking=False)
                caption = get_ovis2_5_caption(ovis2_model, path, prompt, max_new_tokens)
            
            if caption is None or caption.strip() == "":
                print(f"Skipping {name} due to None caption or empty response.")
                # Log the skipped image with reason
                with open(log_file_path, 'a') as f:
                    f.write(f"Skipped image: {name} - Reason: None caption or empty response\n")
                # Remove the image from all_items since we're skipping it
                if name in all_items:
                    del all_items[name]
                continue

            all_items[name]['Caption'].append(caption)
            
            print(f"Processed {i+1}/{len(image_paths)}: {name} - {caption}")
            
        except Exception as e:
            print(f"Error processing {name}: {str(e)}")
            # Log the error
            with open(log_file_path, 'a') as f:
                f.write(f"Error processing {name}: {str(e)}\n")
            # Remove the image from all_items since we're skipping it
            if name in all_items:
                del all_items[name]
            continue
        
        # Save progress periodically
        if (i + 1) % 10 == 0:
            current_date = datetime.datetime.now().strftime("%Y%m%d")
            temp_output_path = output_json_path or f'JSONS/ALL_images_obj_desc_no_background{current_date}.jsonl'
            
            with jsonlines.open(temp_output_path, mode='w') as writer:
                for file in all_items:
                    writer.write(all_items[file])
            print(f"Progress saved to {temp_output_path}")
    
    # Save final results
    if output_json_path is None:
        current_date = datetime.datetime.now().strftime("%Y%m%d")
        output_json_path = f'JSONS/ALL_images_obj_desc_no_background{current_date}.jsonl'
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    
    with jsonlines.open(output_json_path, mode='w') as writer:
        for file in all_items:
            writer.write(all_items[file])
    
    print(f"Final results saved to {output_json_path}")
    
    # Log summary of skipped images
    skipped_count = len([f for f in os.listdir(input_folder_path) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff'))]) - len(all_items)
    if skipped_count > 0:
        with open(log_file_path, 'a') as f:
            f.write(f"\nProcessing completed at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Total images skipped: {skipped_count}\n")
        print(f"Processing completed. {skipped_count} images were skipped. Check log file: {log_file_path}")
    else:
        print("Processing completed. No images were skipped.")
    
    return all_items


def example_usage():
    """Example of how to use the vlm_QAs_to_json function with both model types."""
    
    # Example 1: Using Ovis2 model (default)
    result_ovis2 = vlm_QAs_to_json(
        input_folder_path="/path/to/input/images",
        output_json_path="/path/to/output/ovis2_output.jsonl",
        prompt_text="Make your best guess of what might be happening in this scene in one sentence. Avoid mentioning objects that do not aid in understanding the context of the scene.",
        num_descriptions=3,
        model_type="ovis2"  # This is the default
    )
    
    # Example 2: Using OpenAI model
    result_openai = vlm_QAs_to_json(
        input_folder_path="/path/to/input/images",
        output_json_path="/path/to/output/openai_output.jsonl",
        prompt_text="List the names of all objects in the scene, do NOT mention the objects that would be considered as background, each separated by a comma. Describe each object as specific as possible. The format MUST looks like: 'red car, blue car, man in black'. If you cannot identify any object, please write 'None'.",
        num_descriptions=3,
        model_type="openai",
        model="chatgpt-4o-latest"
    )
    
    return result_ovis2, result_openai


if __name__ == "__main__":
    # Example usage
    result_ovis2, result_openai = example_usage() 