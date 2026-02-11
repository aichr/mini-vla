# Mini VLA

A minimal Vision-Language-Action (VLA) model implementation using Qwen2-VL-2B as the vision-language backbone. This project demonstrates how to fine-tune a VLM for robotics manipulation tasks.

## Overview

This project implements a simple VLA model that:
- Takes an image and natural language instruction as input
- Outputs end-effector poses (x, y, z, roll, pitch, yaw, gripper state)
- Uses Qwen2-VL-2B-Instruct as the vision-language backbone
- Includes training and inference scripts

## Installation

### Requirements

- Python 3.9+
- PyTorch 2.0+
- CUDA-capable GPU (recommended, but CPU works for inference)

### Setup

```bash
# Clone the repository
git clone https://github.com/aichronology/mini-vla.git
cd mini-vla

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Quick Start

### 1. Prepare Data

The project includes a synthetic dataset generator for quick testing:

```bash
python src/dataset.py --output_dir ./data --num_samples 1000
```

For real robotics data, download the Bridge Dataset:

```bash
# Using HuggingFace datasets
python -c "from datasets import load_dataset; ds = load_dataset('bridge_dataset', split='train')"
```

### 2. Training

Train the VLA model with default settings:

```bash
python src/train.py --config configs/config.yaml
```

Or with custom arguments:

```bash
python src/train.py \
    --model_name_or_path Qwen/Qwen2-VL-2B-Instruct \
    --data_dir ./data \
    --output_dir ./outputs \
    --num_train_epochs 10 \
    --batch_size 4 \
    --learning_rate 1e-4
```

### 3. Inference

Run inference on a single image:

```bash
python src/test.py \
    --model_path ./outputs/checkpoint-final \
    --image_path path/to/image.jpg \
    --instruction "Pick up the red block"
```

Or use the interactive mode:

```bash
python src/test.py \
    --model_path ./outputs/checkpoint-final \
    --interactive
```

## Model Architecture

```
Input: Image + Text Instruction
    ↓
[Qwen2-VL-2B Vision Encoder + LLM]
    ↓
[Action Head (MLP)]
    ↓
Output: [x, y, z, roll, pitch, yaw, gripper]
```

The action head is a simple 2-layer MLP that maps the LLM's hidden states to 7D action vectors.

## Project Structure

```
mini-vla/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── configs/
│   └── config.yaml       # Training configuration
└── src/
    ├── model.py          # VLA model definition
    ├── dataset.py        # Data loading and preprocessing
    ├── train.py          # Training script
    └── test.py           # Inference script
```

## Training Configuration

Edit `configs/config.yaml` to customize training:

```yaml
model:
  name: "Qwen/Qwen2-VL-2B-Instruct"
  freeze_vision: true          # Freeze vision encoder
  freeze_llm: false            # Fine-tune LLM
  action_dim: 7                # x, y, z, roll, pitch, yaw, gripper

training:
  batch_size: 4
  num_epochs: 10
  learning_rate: 1e-4
  warmup_steps: 500
  max_grad_norm: 1.0
  save_steps: 500
  eval_steps: 500
```

## Dataset Format

### Synthetic Dataset

The included synthetic dataset generates random images with geometric shapes and corresponding pick-and-place instructions.

### Bridge Dataset Format

For real robotics data, expected format:

```python
{
    "images": [PIL.Image],           # List of trajectory images
    "instruction": str,               # Natural language instruction
    "actions": np.ndarray             # Shape: (T, 7) - T timesteps, 7 action dims
}
```

## Action Space

The model outputs 7-dimensional continuous actions:
- **x, y, z**: End-effector position (meters)
- **roll, pitch, yaw**: End-effector orientation (radians)
- **gripper**: Gripper state (0 = open, 1 = closed)

## Tips for Training

1. **Start Small**: Use the synthetic dataset to verify the pipeline works
2. **Freeze Vision**: Keep the vision encoder frozen initially to save memory
3. **Gradual Unfreezing**: Unfreeze LLM layers gradually for better fine-tuning
4. **Mixed Precision**: Use `fp16` or `bf16` to speed up training
5. **Gradient Accumulation**: Increase effective batch size with limited GPU memory

## Troubleshooting

### Out of Memory

```bash
# Reduce batch size and use gradient accumulation
python src/train.py --batch_size 1 --gradient_accumulation_steps 4
```

### Slow Training

```bash
# Use bf16 mixed precision (on Ampere GPUs)
python src/train.py --bf16 --dataloader_num_workers 4
```

## Citation

If you use this code, please cite:

```bibtex
@software{mini_vla,
  title = {Mini VLA: A Minimal Vision-Language-Action Model},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/aichronology/mini-vla}
}
```

## Acknowledgments

- [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL) for the VLM backbone
- [Open X-Embodiment](https://robotics-transformer-x.github.io/) for robotics datasets
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) for the training infrastructure

## License

MIT License - See LICENSE file for details
