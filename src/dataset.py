"""
Dataset loading and preprocessing for VLA training.

Supports:
1. Synthetic dataset generation for quick testing
2. Bridge Dataset from Open X-Embodiment
3. Custom dataset format
"""

import os
import json
import random
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image, ImageDraw, ImageFont
from transformers import Qwen2VLProcessor


# Action normalization constants (for Bridge-like datasets)
ACTION_MEAN = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5])  # Adjust based on your data
ACTION_STD = np.array([0.1, 0.1, 0.1, 0.5, 0.5, 0.5, 0.5])   # Adjust based on your data


@dataclass
class VLAExample:
    """Single example in the VLA dataset."""
    image: Image.Image
    instruction: str
    action: np.ndarray  # Shape: (7,) for [x, y, z, roll, pitch, yaw, gripper]


def normalize_action(action: np.ndarray) -> np.ndarray:
    """Normalize actions to zero mean and unit variance."""
    return (action - ACTION_MEAN) / ACTION_STD


def denormalize_action(action: np.ndarray) -> np.ndarray:
    """Denormalize actions back to original scale."""
    return action * ACTION_STD + ACTION_MEAN


class SyntheticRoboticsDataset(Dataset):
    """
    Synthetic dataset for quick testing.
    
    Generates simple scenes with colored blocks and random pick-and-place tasks.
    Actions are generated to move from one block to another.
    """
    
    COLORS = ["red", "blue", "green", "yellow", "purple", "orange"]
    SHAPES = ["block", "circle", "triangle"]
    
    def __init__(
        self,
        num_samples: int = 1000,
        image_size: int = 448,
        seed: int = 42,
        normalize: bool = True,
    ):
        self.num_samples = num_samples
        self.image_size = image_size
        self.normalize_actions = normalize
        self.seed = seed
        
        random.seed(seed)
        np.random.seed(seed)
        
        # Pre-generate all samples
        self.samples = [self._generate_sample(i) for i in range(num_samples)]
    
    def _generate_sample(self, idx: int) -> VLAExample:
        """Generate a single synthetic sample."""
        random.seed(self.seed + idx)
        np.random.seed(self.seed + idx)
        
        # Create blank image
        img = Image.new('RGB', (self.image_size, self.image_size), color='lightgray')
        draw = ImageDraw.Draw(img)
        
        # Random number of objects (2-4)
        num_objects = random.randint(2, 4)
        objects = []
        
        for i in range(num_objects):
            color = random.choice(self.COLORS)
            shape = random.choice(self.SHAPES)
            
            # Random position (avoiding edges)
            x = random.randint(50, self.image_size - 50)
            y = random.randint(50, self.image_size - 50)
            size = random.randint(30, 60)
            
            objects.append({
                'color': color,
                'shape': shape,
                'x': x,
                'y': y,
                'size': size,
            })
            
            # Draw object
            color_rgb = {
                'red': (255, 0, 0),
                'blue': (0, 0, 255),
                'green': (0, 255, 0),
                'yellow': (255, 255, 0),
                'purple': (128, 0, 128),
                'orange': (255, 165, 0),
            }[color]
            
            if shape == 'block':
                draw.rectangle(
                    [x - size//2, y - size//2, x + size//2, y + size//2],
                    fill=color_rgb,
                    outline='black',
                    width=2
                )
            elif shape == 'circle':
                draw.ellipse(
                    [x - size//2, y - size//2, x + size//2, y + size//2],
                    fill=color_rgb,
                    outline='black',
                    width=2
                )
            elif shape == 'triangle':
                points = [
                    (x, y - size//2),
                    (x - size//2, y + size//2),
                    (x + size//2, y + size//2),
                ]
                draw.polygon(points, fill=color_rgb, outline='black')
        
        # Select source and target objects
        source_obj = objects[0]
        target_obj = objects[1] if len(objects) > 1 else objects[0]
        
        # Create instruction
        instructions = [
            f"Move the {source_obj['color']} {source_obj['shape']} to the {target_obj['color']} {target_obj['shape']}",
            f"Pick up the {source_obj['color']} {source_obj['shape']} and place it on the {target_obj['color']} {target_obj['shape']}",
            f"Grasp the {source_obj['color']} {source_obj['shape']} and move it to the {target_obj['color']} {source_obj['shape']}",
            f"Take the {source_obj['color']} {source_obj['shape']} and put it on the {target_obj['color']} {target_obj['shape']}",
        ]
        instruction = random.choice(instructions)
        
        # Generate action (simple relative positioning)
        # Action: [dx, dy, dz, roll, pitch, yaw, gripper]
        dx = (target_obj['x'] - source_obj['x']) / self.image_size  # Normalize to [-1, 1]
        dy = (target_obj['y'] - source_obj['y']) / self.image_size
        dz = 0.0  # No height change in 2D
        roll = random.uniform(-0.1, 0.1)
        pitch = random.uniform(-0.1, 0.1)
        yaw = random.uniform(-0.5, 0.5)
        gripper = random.uniform(0.0, 1.0)  # Random gripper state
        
        action = np.array([dx, dy, dz, roll, pitch, yaw, gripper], dtype=np.float32)
        
        if self.normalize_actions:
            action = normalize_action(action)
        
        return VLAExample(image=img, instruction=instruction, action=action)
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> VLAExample:
        return self.samples[idx]


class BridgeDataset(Dataset):
    """
    Dataset loader for Bridge Dataset from Open X-Embodiment.
    
    Expected data format:
    {
        "images": List[PIL.Image],  # Trajectory images
        "instruction": str,
        "actions": np.ndarray,  # Shape: (T, 7)
    }
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        image_key: str = "image",
        instruction_key: str = "instruction",
        action_key: str = "action",
        normalize: bool = True,
        max_samples: int = -1,
    ):
        self.data_dir = data_dir
        self.split = split
        self.image_key = image_key
        self.instruction_key = instruction_key
        self.action_key = action_key
        self.normalize_actions = normalize
        
        # Load dataset
        self.samples = self._load_data()
        
        if max_samples > 0:
            self.samples = self.samples[:max_samples]
    
    def _load_data(self) -> List[Dict[str, Any]]:
        """Load data from disk."""
        data_file = os.path.join(self.data_dir, f"{self.split}.json")
        
        if not os.path.exists(data_file):
            raise FileNotFoundError(
                f"Data file not found: {data_file}. "
                f"Please prepare your data or use synthetic dataset."
            )
        
        with open(data_file, 'r') as f:
            data = json.load(f)
        
        return data
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> VLAExample:
        sample = self.samples[idx]
        
        # Load image
        if isinstance(sample[self.image_key], str):
            image_path = os.path.join(self.data_dir, sample[self.image_key])
            image = Image.open(image_path).convert('RGB')
        else:
            image = sample[self.image_key]
        
        # Get instruction
        instruction = sample[self.instruction_key]
        
        # Get action (first timestep for now)
        action = np.array(sample[self.action_key], dtype=np.float32)
        if action.ndim > 1:
            action = action[0]  # Take first action in trajectory
        
        if self.normalize_actions:
            action = normalize_action(action)
        
        return VLAExample(image=image, instruction=instruction, action=action)


class VLACollator:
    """
    Collator for batching VLA examples.
    
    Handles image preprocessing and tokenization.
    """
    
    def __init__(
        self,
        processor: Qwen2VLProcessor,
        max_length: int = 2048,
    ):
        self.processor = processor
        self.max_length = max_length
    
    def __call__(self, examples: List[VLAExample]) -> Dict[str, torch.Tensor]:
        """Collate a list of examples into a batch."""
        images = []
        texts = []
        actions = []
        
        for ex in examples:
            images.append(ex.image)
            texts.append(ex.instruction)
            actions.append(ex.action)
        
        # Process images and text with Qwen2VL processor
        # Format: <|vision_start|><|image_pad|><|vision_end|>instruction
        formatted_texts = []
        for text in texts:
            formatted_text = f"<|vision_start|><|image_pad|><|vision_end|>{text}"
            formatted_texts.append(formatted_text)
        
        # Process batch
        batch = self.processor(
            text=formatted_texts,
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        
        # Add actions
        batch['actions'] = torch.tensor(np.array(actions), dtype=torch.float32)
        
        return batch


def create_synthetic_dataset(
    output_dir: str,
    num_train: int = 1000,
    num_eval: int = 100,
    image_size: int = 448,
    seed: int = 42,
) -> Tuple[SyntheticRoboticsDataset, SyntheticRoboticsDataset]:
    """
    Create and optionally save synthetic datasets.
    
    Args:
        output_dir: Directory to save datasets
        num_train: Number of training samples
        num_eval: Number of evaluation samples
        image_size: Size of generated images
        seed: Random seed
        
    Returns:
        train_dataset, eval_dataset
    """
    os.makedirs(output_dir, exist_ok=True)
    
    train_dataset = SyntheticRoboticsDataset(
        num_samples=num_train,
        image_size=image_size,
        seed=seed,
    )
    
    eval_dataset = SyntheticRoboticsDataset(
        num_samples=num_eval,
        image_size=image_size,
        seed=seed + 1000,  # Different seed
    )
    
    print(f"[Dataset] Created synthetic dataset:")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Eval: {len(eval_dataset)} samples")
    
    # Save sample images for inspection
    sample_dir = os.path.join(output_dir, "samples")
    os.makedirs(sample_dir, exist_ok=True)
    
    for i in range(min(5, len(train_dataset))):
        sample = train_dataset[i]
        sample.image.save(os.path.join(sample_dir, f"sample_{i}.png"))
        with open(os.path.join(sample_dir, f"sample_{i}.txt"), 'w') as f:
            f.write(f"Instruction: {sample.instruction}\n")
            f.write(f"Action: {sample.action}\n")
    
    print(f"[Dataset] Saved sample images to {sample_dir}")
    
    return train_dataset, eval_dataset


def load_bridge_dataset(
    data_dir: str,
    split: str = "train",
    normalize: bool = True,
    max_samples: int = -1,
) -> BridgeDataset:
    """
    Load Bridge Dataset.
    
    Args:
        data_dir: Directory containing the dataset
        split: Dataset split ("train" or "eval")
        normalize: Whether to normalize actions
        max_samples: Maximum number of samples to load (-1 for all)
        
    Returns:
        BridgeDataset instance
    """
    return BridgeDataset(
        data_dir=data_dir,
        split=split,
        normalize=normalize,
        max_samples=max_samples,
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate synthetic robotics dataset")
    parser.add_argument("--output_dir", type=str, default="./data", help="Output directory")
    parser.add_argument("--num_train", type=int, default=1000, help="Number of training samples")
    parser.add_argument("--num_eval", type=int, default=100, help="Number of eval samples")
    parser.add_argument("--image_size", type=int, default=448, help="Image size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    train_ds, eval_ds = create_synthetic_dataset(
        output_dir=args.output_dir,
        num_train=args.num_train,
        num_eval=args.num_eval,
        image_size=args.image_size,
        seed=args.seed,
    )
    
    # Test loading a sample
    sample = train_ds[0]
    print(f"\n[Dataset] Sample loaded:")
    print(f"  Image size: {sample.image.size}")
    print(f"  Instruction: {sample.instruction}")
    print(f"  Action shape: {sample.action.shape}")
    print(f"  Action values: {sample.action}")
