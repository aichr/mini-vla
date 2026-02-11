"""
Training script for Mini VLA model.

Supports:
- Mixed precision training (fp16/bf16)
- Gradient accumulation
- Learning rate scheduling
- Checkpoint saving and resuming
- TensorBoard logging
"""

import os
import sys
import yaml
import logging
import argparse
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from transformers import (
    Qwen2VLProcessor,
    TrainingArguments,
    Trainer,
    set_seed,
    get_cosine_schedule_with_warmup,
)
from transformers.trainer_callback import TrainerCallback

# Import local modules
sys.path.insert(0, str(Path(__file__).parent))
from model import MiniVLA, create_vla_model
from dataset import (
    SyntheticRoboticsDataset,
    BridgeDataset,
    VLACollator,
    create_synthetic_dataset,
    load_bridge_dataset,
)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class VLAModelWrapper(nn.Module):
    """
    Wrapper to make MiniVLA compatible with HuggingFace Trainer.
    """
    
    def __init__(self, model: MiniVLA):
        super().__init__()
        self.model = model
    
    def forward(self, **kwargs):
        """Forward pass returning loss for Trainer."""
        outputs = self.model(**kwargs, return_dict=True)
        return outputs


class ActionPredictionCallback(TrainerCallback):
    """Callback to log action prediction examples during training."""
    
    def __init__(self, eval_dataset, processor, num_examples=3):
        self.eval_dataset = eval_dataset
        self.processor = processor
        self.num_examples = num_examples
    
    def on_evaluate(self, args, state, control, model=None, eval_dataloader=None, **kwargs):
        if model is None:
            return
        
        model.eval()
        logger.info("\n[Eval] Sample predictions:")
        
        # Get a few examples
        for i in range(min(self.num_examples, len(self.eval_dataset))):
            sample = self.eval_dataset[i]
            
            # Prepare inputs
            collator = VLACollator(self.processor)
            batch = collator([sample])
            
            # Move to device
            device = next(model.parameters()).device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                    for k, v in batch.items()}
            
            # Predict
            with torch.no_grad():
                outputs = model(**batch)
                pred_actions = outputs['actions'][0].cpu().numpy()
                true_actions = sample.action
            
            logger.info(f"  Example {i+1}:")
            logger.info(f"    Instruction: {sample.instruction}")
            logger.info(f"    Predicted: {pred_actions}")
            logger.info(f"    True:      {true_actions}")
            logger.info(f"    MSE:       {((pred_actions - true_actions) ** 2).mean():.6f}")


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_datasets(config: dict, processor: Qwen2VLProcessor):
    """Create training and evaluation datasets."""
    data_config = config.get('data', {})
    data_dir = data_config.get('data_dir', './data')
    
    # Check if Bridge data exists
    train_file = os.path.join(data_dir, data_config.get('train_file', 'train.json'))
    
    if os.path.exists(train_file):
        logger.info(f"[Dataset] Loading Bridge dataset from {data_dir}")
        train_dataset = load_bridge_dataset(
            data_dir=data_dir,
            split="train",
            max_samples=data_config.get('max_samples', -1),
        )
        eval_dataset = load_bridge_dataset(
            data_dir=data_dir,
            split="eval",
            max_samples=data_config.get('max_samples', -1),
        )
    else:
        logger.info("[Dataset] Bridge data not found, creating synthetic dataset")
        train_dataset, eval_dataset = create_synthetic_dataset(
            output_dir=data_dir,
            num_train=1000,
            num_eval=100,
            image_size=data_config.get('image_size', 448),
            seed=42,
        )
    
    return train_dataset, eval_dataset


class VLATrainer(Trainer):
    """Custom trainer for VLA model."""
    
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        """Compute MSE loss for action prediction."""
        # Remove 'labels' if present (not used in our VLA model)
        inputs.pop('labels', None)
        
        outputs = model(**inputs, return_dict=True)
        loss = outputs['loss']
        
        return (loss, outputs) if return_outputs else loss


def main():
    parser = argparse.ArgumentParser(description="Train Mini VLA model")
    parser.add_argument("--config", type=str, default="configs/config.yaml",
                       help="Path to config file")
    parser.add_argument("--model_name_or_path", type=str, default=None,
                       help="Override model name from config")
    parser.add_argument("--output_dir", type=str, default=None,
                       help="Override output directory from config")
    parser.add_argument("--data_dir", type=str, default=None,
                       help="Override data directory from config")
    parser.add_argument("--num_train_epochs", type=int, default=None,
                       help="Override number of epochs from config")
    parser.add_argument("--batch_size", type=int, default=None,
                       help="Override batch size from config")
    parser.add_argument("--learning_rate", type=float, default=None,
                       help="Override learning rate from config")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                       help="Resume training from checkpoint")
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    data_config = config.get('data', {})
    output_config = config.get('output', {})
    
    # Override with command line args
    model_name = args.model_name_or_path or model_config.get('name', 'Qwen/Qwen2-VL-2B-Instruct')
    output_dir = args.output_dir or output_config.get('output_dir', './outputs')
    data_dir = args.data_dir or data_config.get('data_dir', './data')
    
    if args.num_train_epochs is not None:
        training_config['num_train_epochs'] = args.num_train_epochs
    if args.batch_size is not None:
        training_config['batch_size'] = args.batch_size
    if args.learning_rate is not None:
        training_config['learning_rate'] = args.learning_rate
    
    # Set seed
    seed = training_config.get('seed', 42)
    set_seed(seed)
    logger.info(f"[Training] Seed set to {seed}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Initialize processor
    logger.info(f"[Model] Loading processor from {model_name}")
    processor = Qwen2VLProcessor.from_pretrained(model_name, trust_remote_code=True)
    
    # Create datasets
    train_dataset, eval_dataset = create_datasets(config, processor)
    
    # Create model
    logger.info(f"[Model] Creating VLA model with {model_name}")
    dtype = torch.bfloat16 if training_config.get('bf16', False) else (
        torch.float16 if training_config.get('fp16', False) else torch.float32
    )
    
    model = create_vla_model(
        model_name=model_name,
        action_dim=model_config.get('action_dim', 7),
        action_head_hidden_dim=model_config.get('action_head_hidden_dim', 512),
        freeze_vision=model_config.get('freeze_vision', True),
        freeze_llm=model_config.get('freeze_llm', False),
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
        trust_remote_code=True,
    )
    
    # Log model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"[Model] Total parameters: {total_params:,}")
    logger.info(f"[Model] Trainable parameters: {trainable_params:,}")
    logger.info(f"[Model] Trainable: {trainable_params/total_params*100:.2f}%")
    
    # Create collator
    collator = VLACollator(
        processor=processor,
        max_length=model_config.get('max_seq_length', 2048),
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=output_config.get('overwrite_output_dir', False),
        
        # Training hyperparameters
        num_train_epochs=training_config.get('num_train_epochs', 10),
        max_steps=training_config.get('max_steps', -1),
        per_device_train_batch_size=training_config.get('batch_size', 4),
        per_device_eval_batch_size=training_config.get('batch_size', 4),
        gradient_accumulation_steps=training_config.get('gradient_accumulation_steps', 2),
        
        # Optimizer
        learning_rate=training_config.get('learning_rate', 1e-4),
        weight_decay=training_config.get('weight_decay', 0.01),
        adam_beta1=training_config.get('adam_beta1', 0.9),
        adam_beta2=training_config.get('adam_beta2', 0.999),
        adam_epsilon=training_config.get('adam_epsilon', 1e-8),
        max_grad_norm=training_config.get('max_grad_norm', 1.0),
        
        # Schedule
        lr_scheduler_type=training_config.get('lr_scheduler_type', 'cosine'),
        warmup_ratio=training_config.get('warmup_ratio', 0.03),
        warmup_steps=training_config.get('warmup_steps', 500),
        
        # Precision
        fp16=training_config.get('fp16', False),
        bf16=training_config.get('bf16', True),
        
        # Logging and saving
        logging_steps=training_config.get('logging_steps', 10),
        save_steps=training_config.get('save_steps', 500),
        save_total_limit=training_config.get('save_total_limit', 3),
        evaluation_strategy="steps",
        eval_steps=training_config.get('eval_steps', 500),
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        
        # Data loading
        dataloader_num_workers=training_config.get('dataloader_num_workers', 4),
        dataloader_pin_memory=training_config.get('dataloader_pin_memory', True),
        remove_unused_columns=training_config.get('remove_unused_columns', False),
        
        # Other
        seed=seed,
        report_to=training_config.get('report_to', 'tensorboard'),
        run_name=f"mini-vla-{seed}",
    )
    
    # Create trainer
    trainer = VLATrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        callbacks=[ActionPredictionCallback(eval_dataset, processor, num_examples=3)],
    )
    
    # Resume from checkpoint if specified
    resume_checkpoint = args.resume_from_checkpoint or output_config.get('resume_from_checkpoint')
    
    # Train
    logger.info("[Training] Starting training...")
    trainer.train(resume_from_checkpoint=resume_checkpoint)
    
    # Save final model
    final_checkpoint_dir = os.path.join(output_dir, "checkpoint-final")
    logger.info(f"[Training] Saving final model to {final_checkpoint_dir}")
    trainer.save_model(final_checkpoint_dir)
    processor.save_pretrained(final_checkpoint_dir)
    
    # Evaluate
    logger.info("[Training] Running final evaluation...")
    metrics = trainer.evaluate()
    logger.info(f"[Training] Final metrics: {metrics}")
    
    logger.info("[Training] Training complete!")


if __name__ == "__main__":
    main()
