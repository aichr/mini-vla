"""
Inference script for Mini VLA model.

Supports:
- Single image inference
- Batch inference
- Interactive mode
- Action visualization
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Optional, Union, List

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from transformers import Qwen2VLProcessor

# Import local modules
sys.path.insert(0, str(Path(__file__).parent))
from model import MiniVLA
from dataset import denormalize_action, ACTION_MEAN, ACTION_STD


def load_model(model_path: str, device: str = "auto") -> tuple:
    """
    Load the VLA model and processor.
    
    Args:
        model_path: Path to the checkpoint directory
        device: Device to load model on
        
    Returns:
        (model, processor) tuple
    """
    print(f"[Inference] Loading model from {model_path}")
    
    # Load processor
    processor = Qwen2VLProcessor.from_pretrained(model_path, trust_remote_code=True)
    
    # Load model
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    
    model = MiniVLA.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map=device if device == "cuda" else None,
        trust_remote_code=True,
    )
    
    if device == "cpu":
        model = model.to(device)
    
    model.eval()
    
    print(f"[Inference] Model loaded on {device}")
    return model, processor


def predict_action(
    model: MiniVLA,
    processor: Qwen2VLProcessor,
    image: Union[Image.Image, str, np.ndarray],
    instruction: str,
    device: str = "auto",
    normalize: bool = True,
) -> np.ndarray:
    """
    Predict action from image and instruction.
    
    Args:
        model: VLA model
        processor: Qwen2VL processor
        image: Input image (PIL Image, path, or numpy array)
        instruction: Natural language instruction
        device: Device to run inference on
        normalize: Whether to denormalize actions
        
    Returns:
        Predicted action as numpy array (7,)
    """
    # Load image if path provided
    if isinstance(image, str):
        image = Image.open(image).convert('RGB')
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    
    # Format text
    formatted_text = f"<|vision_start|><|image_pad|><|vision_end|>{instruction}"
    
    # Process inputs
    inputs = processor(
        text=formatted_text,
        images=image,
        return_tensors="pt",
        padding=True,
    )
    
    # Move to device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
              for k, v in inputs.items()}
    
    # Predict
    with torch.no_grad():
        outputs = model.predict_action(**inputs)
        action = outputs.cpu().numpy()[0]  # Get first (and only) prediction
    
    # Denormalize if needed
    if normalize:
        action = denormalize_action(action)
    
    return action


def visualize_prediction(
    image: Image.Image,
    instruction: str,
    action: np.ndarray,
    output_path: Optional[str] = None,
    show: bool = False,
) -> Image.Image:
    """
    Visualize the predicted action on the image.
    
    Args:
        image: Input image
        instruction: The instruction given
        action: Predicted action (7,)
        output_path: Optional path to save visualization
        show: Whether to display the image
        
    Returns:
        Annotated image
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    
    # Try to load a font, use default if not available
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except:
        font = ImageFont.load_default()
        small_font = ImageFont.load_default()
    
    # Draw instruction
    draw.rectangle([0, 0, img.width, 60], fill='black', outline='white')
    draw.text((10, 10), f"Instruction: {instruction}", fill='white', font=font)
    
    # Draw action info
    action_text = f"Action: x={action[0]:.3f}, y={action[1]:.3f}, z={action[2]:.3f}"
    orient_text = f"r={action[3]:.3f}, p={action[4]:.3f}, y={action[5]:.3f}, gripper={action[6]:.3f}"
    draw.text((10, 35), action_text, fill='white', font=small_font)
    draw.text((10, 50), orient_text, fill='white', font=small_font)
    
    # Visualize gripper state with color
    gripper_color = 'green' if action[6] > 0.5 else 'red'
    draw.rectangle([img.width - 80, 10, img.width - 20, 50], 
                   fill=gripper_color, outline='white', width=2)
    draw.text((img.width - 75, 25), "Grip", fill='white', font=small_font)
    
    # Draw arrow indicating movement direction (using x, y)
    center_x = img.width // 2
    center_y = img.height // 2
    
    # Scale for visualization (arbitrary scaling for visibility)
    arrow_scale = 100
    end_x = int(center_x + action[0] * arrow_scale)
    end_y = int(center_y + action[1] * arrow_scale)
    
    draw.line([(center_x, center_y), (end_x, end_y)], fill='yellow', width=3)
    draw.ellipse([end_x-5, end_y-5, end_x+5, end_y+5], fill='yellow')
    
    # Save if requested
    if output_path:
        img.save(output_path)
        print(f"[Inference] Visualization saved to {output_path}")
    
    # Show if requested
    if show:
        img.show()
    
    return img


def interactive_mode(model: MiniVLA, processor: Qwen2VLProcessor, device: str = "auto"):
    """
    Run interactive inference mode.
    
    Args:
        model: VLA model
        processor: Qwen2VL processor
        device: Device to run on
    """
    print("\n" + "="*60)
    print("Mini VLA - Interactive Mode")
    print("="*60)
    print("\nCommands:")
    print("  image <path>     - Load an image")
    print("  instruct <text>  - Set instruction")
    print("  predict          - Run prediction")
    print("  visualize        - Visualize last prediction")
    print("  batch <dir>      - Run batch inference on directory")
    print("  quit/exit        - Exit")
    print("="*60 + "\n")
    
    current_image: Optional[Image.Image] = None
    current_instruction: str = "Pick up the object"
    last_action: Optional[np.ndarray] = None
    
    while True:
        try:
            command = input("\n> ").strip()
            
            if not command:
                continue
            
            parts = command.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""
            
            if cmd in ["quit", "exit", "q"]:
                print("[Inference] Goodbye!")
                break
            
            elif cmd == "image":
                if not arg:
                    print("[Error] Usage: image <path>")
                    continue
                if not os.path.exists(arg):
                    print(f"[Error] Image not found: {arg}")
                    continue
                current_image = Image.open(arg).convert('RGB')
                print(f"[Inference] Loaded image: {arg} ({current_image.size})")
            
            elif cmd == "instruct":
                if not arg:
                    print("[Error] Usage: instruct <text>")
                    continue
                current_instruction = arg
                print(f"[Inference] Instruction set: {current_instruction}")
            
            elif cmd == "predict":
                if current_image is None:
                    print("[Error] No image loaded. Use 'image <path>' first.")
                    continue
                
                print(f"[Inference] Predicting with instruction: {current_instruction}")
                last_action = predict_action(
                    model, processor, current_image, 
                    current_instruction, device
                )
                
                print("\nPredicted Action:")
                print(f"  Position:    x={last_action[0]:.4f}, y={last_action[1]:.4f}, z={last_action[2]:.4f}")
                print(f"  Orientation: roll={last_action[3]:.4f}, pitch={last_action[4]:.4f}, yaw={last_action[5]:.4f}")
                print(f"  Gripper:     {last_action[6]:.4f} ({'closed' if last_action[6] > 0.5 else 'open'})")
            
            elif cmd == "visualize":
                if current_image is None:
                    print("[Error] No image loaded.")
                    continue
                if last_action is None:
                    print("[Error] No prediction made yet. Use 'predict' first.")
                    continue
                
                output_path = input("Save path (optional, press Enter to skip): ").strip()
                visualize_prediction(
                    current_image, current_instruction, last_action,
                    output_path=output_path if output_path else None,
                    show=True
                )
            
            elif cmd == "batch":
                if not arg:
                    print("[Error] Usage: batch <directory>")
                    continue
                if not os.path.isdir(arg):
                    print(f"[Error] Directory not found: {arg}")
                    continue
                
                image_files = []
                for ext in ['*.jpg', '*.jpeg', '*.png']:
                    image_files.extend(Path(arg).glob(ext))
                
                print(f"[Inference] Found {len(image_files)} images in {arg}")
                
                output_dir = os.path.join(arg, "predictions")
                os.makedirs(output_dir, exist_ok=True)
                
                for i, img_path in enumerate(image_files):
                    print(f"  Processing {i+1}/{len(image_files)}: {img_path.name}")
                    
                    img = Image.open(img_path).convert('RGB')
                    action = predict_action(model, processor, img, current_instruction, device)
                    
                    output_path = os.path.join(output_dir, f"pred_{img_path.stem}.png")
                    visualize_prediction(img, current_instruction, action, output_path)
                
                print(f"[Inference] Batch predictions saved to {output_dir}")
            
            elif cmd == "help":
                print("\nCommands:")
                print("  image <path>     - Load an image")
                print("  instruct <text>  - Set instruction")
                print("  predict          - Run prediction")
                print("  visualize        - Visualize last prediction")
                print("  batch <dir>      - Run batch inference on directory")
                print("  quit/exit        - Exit")
            
            else:
                print(f"[Error] Unknown command: {cmd}. Type 'help' for available commands.")
        
        except KeyboardInterrupt:
            print("\n[Inference] Interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"[Error] {e}")


def main():
    parser = argparse.ArgumentParser(description="Mini VLA Inference")
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to model checkpoint")
    parser.add_argument("--image_path", type=str, default=None,
                       help="Path to input image")
    parser.add_argument("--instruction", type=str, default="Pick up the object",
                       help="Natural language instruction")
    parser.add_argument("--output_path", type=str, default=None,
                       help="Path to save visualization")
    parser.add_argument("--interactive", action="store_true",
                       help="Run in interactive mode")
    parser.add_argument("--device", type=str, default="auto",
                       help="Device to use (auto, cuda, cpu)")
    parser.add_argument("--no_normalize", action="store_true",
                       help="Don't denormalize actions")
    parser.add_argument("--batch_dir", type=str, default=None,
                       help="Directory for batch inference")
    
    args = parser.parse_args()
    
    # Load model
    model, processor = load_model(args.model_path, args.device)
    
    if args.interactive:
        # Interactive mode
        interactive_mode(model, processor, args.device)
    
    elif args.batch_dir:
        # Batch inference
        if not os.path.isdir(args.batch_dir):
            print(f"[Error] Directory not found: {args.batch_dir}")
            return
        
        image_files = []
        for ext in ['*.jpg', '*.jpeg', '*.png']:
            image_files.extend(Path(args.batch_dir).glob(ext))
        
        print(f"[Inference] Found {len(image_files)} images")
        
        output_dir = os.path.join(args.batch_dir, "predictions")
        os.makedirs(output_dir, exist_ok=True)
        
        for i, img_path in enumerate(image_files):
            print(f"  Processing {i+1}/{len(image_files)}: {img_path.name}")
            
            img = Image.open(img_path).convert('RGB')
            action = predict_action(
                model, processor, img, args.instruction, 
                args.device, not args.no_normalize
            )
            
            output_path = os.path.join(output_dir, f"pred_{img_path.stem}.png")
            visualize_prediction(img, args.instruction, action, output_path)
        
        print(f"[Inference] Batch predictions saved to {output_dir}")
    
    elif args.image_path:
        # Single image inference
        if not os.path.exists(args.image_path):
            print(f"[Error] Image not found: {args.image_path}")
            return
        
        print(f"[Inference] Processing: {args.image_path}")
        print(f"[Inference] Instruction: {args.instruction}")
        
        # Load image
        image = Image.open(args.image_path).convert('RGB')
        
        # Predict
        action = predict_action(
            model, processor, image, args.instruction, 
            args.device, not args.no_normalize
        )
        
        # Print results
        print("\nPredicted Action:")
        print(f"  Position:    x={action[0]:.4f}, y={action[1]:.4f}, z={action[2]:.4f}")
        print(f"  Orientation: roll={action[3]:.4f}, pitch={action[4]:.4f}, yaw={action[5]:.4f}")
        print(f"  Gripper:     {action[6]:.4f} ({'closed' if action[6] > 0.5 else 'open'})")
        
        # Visualize if requested
        if args.output_path:
            visualize_prediction(image, args.instruction, action, args.output_path, show=True)
    
    else:
        print("[Error] Please provide --image_path, --batch_dir, or use --interactive mode")
        parser.print_help()


if __name__ == "__main__":
    main()
