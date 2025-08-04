import os
from datetime import datetime

import numpy as np
import torch
from diffusers.image_processor import VaeImageProcessor
from huggingface_hub import snapshot_download
from PIL import Image

from model.cloth_masker import AutoMasker
from model.pipeline import CatVTONPipeline
from utils import init_weight_dtype, resize_and_crop, resize_and_padding

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
# Configuration - replace with your desired settings
CONFIG = {
    "base_model_path": "booksforcharlie/stable-diffusion-inpainting",
    "resume_path": "zhengchong/CatVTON",
    "output_dir": "outputs",
    "width": 768,
    "height": 1024,
    "repaint": False,
    "allow_tf32": True,
    "mixed_precision": "bf16",
    "device": "cuda"
}

# Initialize model components only once
def initialize_components():
    repo_path = snapshot_download(repo_id=CONFIG["resume_path"])
    pipeline = CatVTONPipeline(
        base_ckpt=CONFIG["base_model_path"],
        attn_ckpt=repo_path,
        attn_ckpt_version="mix",
        weight_dtype=init_weight_dtype(CONFIG["mixed_precision"]),
        use_tf32=CONFIG["allow_tf32"],
        device=CONFIG["device"]
    )
    mask_processor = VaeImageProcessor(
        vae_scale_factor=8,
        do_normalize=False,
        do_binarize=True,
        do_convert_grayscale=True
    )
    automasker = AutoMasker(
        densepose_ckpt=os.path.join(repo_path, "DensePose"),
        schp_ckpt=os.path.join(repo_path, "SCHP"),
        device=CONFIG["device"]
    )
    return pipeline, mask_processor, automasker

# Initialize components globally
PIPELINE, MASK_PROCESSOR, AUTOMASKER = initialize_components()

def run_catvton(
    person_image_path: str,
    condition_image_path: str,
    cloth_type: str,
    num_inference_steps: int = 50,
    guidance_scale: float = 2.5,
    seed: int = 42
) -> Image.Image:
    """
    Run the CatVTON pipeline with manual inputs
    
    Args:
        person_image_path: Path to person image
        condition_image_path: Path to clothing image
        cloth_type: Type of clothing ('upper', 'lower', or 'overall')
        num_inference_steps: Number of diffusion steps
        guidance_scale: CFG strength
        seed: Random seed (-1 for random)
    
    Returns:
        Result image as PIL Image
    """
    # Load and process images
    person_image = Image.open(person_image_path).convert("RGB")
    cloth_image = Image.open(condition_image_path).convert("RGB")
    
    person_image = resize_and_crop(person_image, (CONFIG["width"], CONFIG["height"]))
    cloth_image = resize_and_padding(cloth_image, (CONFIG["width"], CONFIG["height"]))

    # Generate mask
    mask = AUTOMASKER(person_image, cloth_type)['mask']
    mask = MASK_PROCESSOR.blur(mask, blur_factor=9)

    # Handle seed
    generator = None
    if seed != -1:
        generator = torch.Generator(device=CONFIG["device"]).manual_seed(seed)

    # Run inference
    result_image = PIPELINE(
        image=person_image,
        condition_image=cloth_image,
        mask=mask,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator
    )[0]

    return result_image

def save_result(result_image: Image.Image) -> str:
    os.makedirs(CONFIG["output_dir"], exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    output_path = os.path.join(CONFIG["output_dir"], f"result_{timestamp}.png")
    result_image.save(output_path)
    return output_path

# Example usage
if __name__ == "__main__":
    # Replace these paths with your actual image paths
    person_img = "/home/abdulrehman/Downloads/CatVTON-edited/istockphoto-507089159-612x612.jpg"
    condition_img = "/home/abdulrehman/Downloads/CatVTON-edited/istockphoto-1198977258-612x612.jpg"
    clothing_type = "overall"  # 'upper', 'lower', or 'overall'
    
    # Generate result
    result = run_catvton(
        person_image_path=person_img,
        condition_image_path=condition_img,
        cloth_type=clothing_type
    )
    
    # Save and show result
    saved_path = save_result(result)
    print(f"Result saved to: {saved_path}")