"""
VLA Model Definition

Implements a Vision-Language-Action model using Qwen2-VL-2B as the backbone
with a simple MLP action head for end-effector pose prediction.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict, List, Union
from transformers import (
    Qwen2VLForConditionalGeneration,
    Qwen2VLProcessor,
    AutoConfig,
)
from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLPreTrainedModel


class ActionHead(nn.Module):
    """
    Simple MLP action head that maps hidden states to action vectors.
    
    Args:
        hidden_size: Size of the LLM hidden states
        action_dim: Number of action dimensions (default: 7 for x,y,z,r,p,y,gripper)
        hidden_dim: Intermediate hidden dimension
        dropout: Dropout rate
    """
    
    def __init__(
        self,
        hidden_size: int,
        action_dim: int = 7,
        hidden_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, action_dim),
        )
        
        # Initialize weights
        for module in self.mlp.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch_size, hidden_size) or (batch_size, seq_len, hidden_size)
        Returns:
            actions: (batch_size, action_dim) or (batch_size, seq_len, action_dim)
        """
        return self.mlp(hidden_states)


class MiniVLA(Qwen2VLPreTrainedModel):
    """
    Mini VLA Model combining Qwen2-VL with an action head.
    
    The model processes images and text instructions through the VLM,
    then uses the final hidden states to predict robot actions.
    """
    
    def __init__(
        self,
        config,
        action_dim: int = 7,
        action_head_hidden_dim: int = 512,
        freeze_vision: bool = True,
        freeze_llm: bool = False,
    ):
        super().__init__(config)
        
        # Load the base VLM model
        self.vlm = Qwen2VLForConditionalGeneration(config)
        
        # Action head
        self.action_head = ActionHead(
            hidden_size=config.hidden_size,
            action_dim=action_dim,
            hidden_dim=action_head_hidden_dim,
        )
        
        # Store config
        self.action_dim = action_dim
        
        # Freeze components if requested
        if freeze_vision:
            self._freeze_vision_encoder()
        
        if freeze_llm:
            self._freeze_llm()
        
        # Post init
        self.post_init()
    
    def _freeze_vision_encoder(self):
        """Freeze the vision encoder (visual backbone)."""
        if hasattr(self.vlm, 'visual'):
            for param in self.vlm.visual.parameters():
                param.requires_grad = False
            print("[Model] Vision encoder frozen")
    
    def _freeze_llm(self):
        """Freeze the language model."""
        if hasattr(self.vlm, 'model'):
            for param in self.vlm.model.parameters():
                param.requires_grad = False
            print("[Model] LLM frozen")
    
    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        pixel_values_videos: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        video_grid_thw: Optional[torch.LongTensor] = None,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        labels: Optional[torch.LongTensor] = None,
        actions: Optional[torch.Tensor] = None,  # Target actions for training
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        **kwargs,
    ):
        """
        Forward pass of the VLA model.
        
        Args:
            pixel_values: Image pixel values
            input_ids: Text token IDs
            attention_mask: Attention mask
            actions: Target actions for training (batch_size, action_dim)
            
        Returns:
            If training (actions provided): loss, action_predictions
            If inference: action_predictions
        """
        # Get hidden states from the VLM
        outputs = self.vlm.model(
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,  # We need hidden states
            return_dict=True,
        )
        
        # Get the last hidden state
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden_size)
        
        # Extract the hidden state at the last token position
        # For action prediction, we use the final token's representation
        if attention_mask is not None:
            # Find the last non-padded token for each sequence
            last_token_indices = attention_mask.sum(dim=1) - 1
            batch_size = hidden_states.size(0)
            final_hidden = hidden_states[
                torch.arange(batch_size, device=hidden_states.device),
                last_token_indices
            ]
        else:
            # If no attention mask, use the last token
            final_hidden = hidden_states[:, -1, :]
        
        # Predict actions
        action_preds = self.action_head(final_hidden)  # (batch, action_dim)
        
        # Calculate loss if target actions are provided
        loss = None
        if actions is not None:
            loss_fn = nn.MSELoss()
            loss = loss_fn(action_preds, actions)
        
        if return_dict:
            return {
                'loss': loss,
                'actions': action_preds,
                'hidden_states': hidden_states,
            }
        
        if loss is not None:
            return loss, action_preds
        return action_preds
    
    @torch.no_grad()
    def predict_action(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        """
        Inference method to predict actions from image and text.
        
        Args:
            pixel_values: Preprocessed image tensor
            input_ids: Text token IDs
            attention_mask: Attention mask
            
        Returns:
            actions: Predicted action tensor (action_dim,)
        """
        self.eval()
        outputs = self.forward(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )
        
        if isinstance(outputs, dict):
            return outputs['actions']
        elif isinstance(outputs, tuple):
            return outputs[1] if len(outputs) > 1 else outputs[0]
        return outputs
    
    def save_pretrained(self, save_directory: str, **kwargs):
        """Save model and action head."""
        import os
        os.makedirs(save_directory, exist_ok=True)
        
        # Save VLM
        self.vlm.save_pretrained(save_directory, **kwargs)
        
        # Save action head separately
        action_head_path = os.path.join(save_directory, "action_head.pt")
        torch.save(self.action_head.state_dict(), action_head_path)
        
        # Save config
        self.config.save_pretrained(save_directory)
        
        # Save additional config
        import json
        vla_config = {
            "action_dim": self.action_dim,
            "action_head_hidden_dim": self.action_head.mlp[0].out_features,
        }
        with open(os.path.join(save_directory, "vla_config.json"), "w") as f:
            json.dump(vla_config, f, indent=2)
    
    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        *model_args,
        **kwargs,
    ):
        """Load model and action head."""
        import os
        import json
        
        # Load VLA config if exists
        vla_config_path = os.path.join(pretrained_model_name_or_path, "vla_config.json")
        if os.path.exists(vla_config_path):
            with open(vla_config_path, "r") as f:
                vla_config = json.load(f)
            kwargs.update(vla_config)
        
        # Load base config
        config = AutoConfig.from_pretrained(pretrained_model_name_or_path)
        
        # Create model
        model = cls(config, **kwargs)
        
        # Load VLM weights
        vlm = Qwen2VLForConditionalGeneration.from_pretrained(
            pretrained_model_name_or_path,
            *model_args,
            **{k: v for k, v in kwargs.items() if k not in vla_config},
        )
        model.vlm = vlm
        
        # Load action head if exists
        action_head_path = os.path.join(pretrained_model_name_or_path, "action_head.pt")
        if os.path.exists(action_head_path):
            action_head_state = torch.load(
                action_head_path,
                map_location="cpu",
                weights_only=True,
            )
            model.action_head.load_state_dict(action_head_state)
        
        return model


def create_vla_model(
    model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
    action_dim: int = 7,
    action_head_hidden_dim: int = 512,
    freeze_vision: bool = True,
    freeze_llm: bool = False,
    torch_dtype: Optional[torch.dtype] = None,
    device_map: Optional[str] = None,
    **kwargs,
) -> MiniVLA:
    """
    Factory function to create a MiniVLA model.
    
    Args:
        model_name: HuggingFace model name or path
        action_dim: Number of action dimensions
        action_head_hidden_dim: Hidden dimension for action head
        freeze_vision: Whether to freeze vision encoder
        freeze_llm: Whether to freeze LLM
        torch_dtype: Data type for model weights
        device_map: Device mapping for model parallelism
        
    Returns:
        MiniVLA model instance
    """
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=True)
    
    model = MiniVLA(
        config=config,
        action_dim=action_dim,
        action_head_hidden_dim=action_head_hidden_dim,
        freeze_vision=freeze_vision,
        freeze_llm=freeze_llm,
    )
    
    # Load pretrained weights for VLM component
    vlm = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        config=config,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
        **kwargs,
    )
    model.vlm = vlm
    
    return model
