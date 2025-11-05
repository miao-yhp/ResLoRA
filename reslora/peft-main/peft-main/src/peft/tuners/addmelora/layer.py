# Copyright 2024-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import warnings
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from peft.tuners.tuners_utils import BaseTunerLayer, check_adapters_to_merge
from peft.utils.other import transpose


class AddMELoraLayer(BaseTunerLayer):
    """
    Base Add-MELoRA layer implementation.
    
    This layer implements the Add-MELoRA method which uses multiple r=1 additive LoRA
    experts combined through summation.
    """
    
    # Adapter layer names that contain trainable parameters
    adapter_layer_names = ("lora_A", "lora_B")
    # Other names that are not trainable parameters
    other_param_names = ("r", "lora_alpha", "scaling", "lora_dropout", "num_experts")
    
    def __init__(self, base_layer: nn.Module, **kwargs) -> None:
        self.base_layer = base_layer
        self.r = {}
        self.lora_alpha = {}
        self.scaling = {}
        self.lora_dropout = nn.ModuleDict({})
        self.lora_A = nn.ModuleDict({})  # Contains ModuleLists of experts
        self.lora_B = nn.ModuleDict({})  # Contains ModuleLists of experts
        self.num_experts = {}
        # Mark the weight as unmerged
        self._disable_adapters = False
        self.merged_adapters = []
        self.kwargs = kwargs
        
        base_layer = self.get_base_layer()
        if isinstance(base_layer, nn.Linear):
            in_features, out_features = base_layer.in_features, base_layer.out_features
        elif isinstance(base_layer, nn.Conv2d):
            in_features, out_features = base_layer.in_channels, base_layer.out_channels
        elif isinstance(base_layer, nn.Embedding):
            in_features, out_features = base_layer.num_embeddings, base_layer.embedding_dim
        else:
            raise ValueError(f"Unsupported layer type {type(base_layer)}")
            
        self.in_features = in_features
        self.out_features = out_features

    def get_base_layer(self) -> nn.Module:
        """Get the base layer."""
        return self.base_layer
    
    @property
    def active_adapter(self) -> str:
        """Get the active adapter name."""
        # Use `active_adapters` to be consistent with other methods
        if hasattr(self, '_active_adapter'):
            return self._active_adapter
        return None
    
    @active_adapter.setter
    def active_adapter(self, adapter_name: str) -> None:
        """Set the active adapter."""
        self._active_adapter = adapter_name
        self.set_adapter(adapter_name)
    
    @property
    def active_adapters(self):
        """Get list of active adapters."""
        if isinstance(self._active_adapter, str):
            return [self._active_adapter] if self._active_adapter is not None else []
        return self._active_adapter or []
    
    def set_adapter(self, adapter_names: Union[str, List[str]]) -> None:
        """Set the active adapter(s)."""
        if isinstance(adapter_names, str):
            adapter_names = [adapter_names]
        self._active_adapter = adapter_names
    
    @property
    def disable_adapters(self) -> bool:
        """Check if adapters are disabled."""
        return self._disable_adapters
    
    @disable_adapters.setter
    def disable_adapters(self, val: bool) -> None:
        """Set disable adapters flag."""
        self._disable_adapters = val
    
    @property
    def merged(self) -> bool:
        """Check if any adapters are merged."""
        return bool(self.merged_adapters)
    
    def _check_merged_adapters_dont_exist(self, adapter_names: List[str]) -> None:
        """Check that adapters are not already merged."""
        for adapter_name in adapter_names:
            if adapter_name in self.merged_adapters:
                raise ValueError(f"Adapter {adapter_name} is already merged.")

        
    def update_layer(
        self, 
        adapter_name: str, 
        r: List[int], 
        lora_alpha: List[float], 
        lora_dropout: float, 
        init_lora_weights: bool,
        **kwargs
    ) -> None:
        """
        Update the layer with new Add-MELoRA adapter.
        
        Args:
            adapter_name: Name of the adapter
            r: List of ranks (all must be 1)
            lora_alpha: List of alpha values for each expert
            lora_dropout: Dropout probability
            init_lora_weights: Whether to initialize weights
        """
        # Validate all ranks are 1
        if any(rank != 1 for rank in r):
            raise ValueError(f"Add-MELoRA only supports r=1 for each expert. Got r={r}")
            
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        self.num_experts[adapter_name] = len(r)
        
        # Initialize dropout
        if lora_dropout > 0:
            self.lora_dropout[adapter_name] = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout[adapter_name] = nn.Identity()
            
        # Create ModuleLists for this adapter's experts
        self.lora_A[adapter_name] = nn.ModuleList()
        self.lora_B[adapter_name] = nn.ModuleList()
        self.scaling[adapter_name] = []
        
        # Create each expert
        for i, rank in enumerate(r):
            # A: [1, in_features] - row vector
            lora_A = nn.Linear(self.in_features, 1, bias=False)
            # B: [out_features, 1] - column vector
            lora_B = nn.Linear(1, self.out_features, bias=False)
            
            self.lora_A[adapter_name].append(lora_A)
            self.lora_B[adapter_name].append(lora_B)
            self.scaling[adapter_name].append(lora_alpha[i])
            
        # Initialize weights
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)
            
        # Move to device
        weight = self.get_base_layer().weight
        self.to(weight.device, dtype=weight.dtype)
        
    def reset_lora_parameters(self, adapter_name: str) -> None:
        """Initialize LoRA A and B matrices."""
        if adapter_name in self.lora_A:
            for i in range(self.num_experts[adapter_name]):
                # Initialize A with kaiming uniform
                nn.init.kaiming_uniform_(self.lora_A[adapter_name][i].weight, a=math.sqrt(5))
                # Initialize B with zeros
                nn.init.zeros_(self.lora_B[adapter_name][i].weight)
                
     # 在 AddMELoraLayer 类中添加这个方法（在 reset_lora_parameters 方法之后）：

    def set_adapter(self, adapter_names: Union[List[str], str]) -> None:
        """
        Set the active adapter(s) for the layer.
        
        Args:
            adapter_names: Name(s) of the adapter(s) to activate
        """
        if isinstance(adapter_names, str):
            adapter_names = [adapter_names]
        
        # Update active adapters
        self.active_adapters = adapter_names
        
        # Set the active adapter property
        if adapter_names:
            self._active_adapter = adapter_names[0]
        else:
            self._active_adapter = None           
    def scale_layer(self, scale: float) -> None:
        """Scale the LoRA layers by the given scale factor."""
        if scale == 1:
            return
            
        for adapter_name in self.active_adapters:
            if adapter_name in self.lora_A:
                for i in range(self.num_experts[adapter_name]):
                    self.scaling[adapter_name][i] *= scale
                    
    def unscale_layer(self, scale: float) -> None:
        """Unscale the LoRA layers by the given scale factor."""
        for adapter_name in self.active_adapters:
            if adapter_name in self.lora_A:
                for i in range(self.num_experts[adapter_name]):
                    self.scaling[adapter_name][i] /= scale


class Linear(nn.Module, AddMELoraLayer):
    """
    Add-MELoRA implementation for Linear layers.
    
    This class implements Add-MELoRA for torch.nn.Linear layers, supporting
    multiple r=1 experts with additive decomposition.
    """
    
    def __init__(
        self,
        base_layer: nn.Module,
        adapter_name: str,
        r: List[int],
        lora_alpha: List[float],
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False,
        init_lora_weights: bool = True,
        is_target_conv_1d_layer: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        AddMELoraLayer.__init__(self, base_layer, **kwargs)
        self.fan_in_fan_out = fan_in_fan_out
        self.is_target_conv_1d_layer = is_target_conv_1d_layer
        
        self._active_adapter = adapter_name
        self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights, **kwargs)
        
    def merge(self, safe_merge: bool = False, adapter_names: Optional[List[str]] = None) -> None:
        """
        Merge the adapter weights into the base weights.
        
        Args:
            safe_merge: If True, check for NaN/Inf during merge
            adapter_names: List of adapter names to merge. If None, merge all active adapters
        """
        adapter_names = check_adapters_to_merge(self, adapter_names)
        if not adapter_names:
            return
            
        for adapter_name in adapter_names:
            if adapter_name in self.lora_A:
                base_layer = self.get_base_layer()
                
                # Compute merged weights
                delta_weight = self.get_delta_weight(adapter_name)
                
                if safe_merge:
                    # Save original weights
                    orig_weights = base_layer.weight.data.clone()
                    orig_dtype = base_layer.weight.data.dtype
                    
                    # Merge
                    base_layer.weight.data = base_layer.weight.data.to(delta_weight.dtype)
                    base_layer.weight.data += delta_weight
                    
                    # Check for issues
                    if not torch.isfinite(base_layer.weight.data).all():
                        base_layer.weight.data = orig_weights.to(orig_dtype)
                        raise ValueError(
                            f"NaNs or Infs found in merged weights. "
                            f"Adapter {adapter_name} seems to be broken"
                        )
                    
                    base_layer.weight.data = base_layer.weight.data.to(orig_dtype)
                else:
                    base_layer.weight.data += delta_weight
                    
                self.merged_adapters.append(adapter_name)
                
    def unmerge(self) -> None:
        """Unmerge all merged adapter weights from the base weights."""
        if not self.merged_adapters:
            return
            
        while self.merged_adapters:
            adapter_name = self.merged_adapters.pop()
            if adapter_name in self.lora_A:
                base_layer = self.get_base_layer()
                delta_weight = self.get_delta_weight(adapter_name)
                base_layer.weight.data -= delta_weight
                
    def get_delta_weight(self, adapter_name: str) -> torch.Tensor:
        """
        Compute the delta weight for the given adapter.
        
        For Add-MELoRA with r=1:
        ΔW = Σ(αᵢ * (Aᵢ ⊗ 1 + 1 ⊗ Bᵢ))
        
        where Aᵢ is the i-th expert's column vector and Bᵢ is the row vector.
        """
        device = self.lora_A[adapter_name][0].weight.device
        dtype = self.lora_A[adapter_name][0].weight.dtype
        
        # Cast to float32 for better numerical stability if needed
        cast_to_fp32 = device.type == "cpu" and dtype in [torch.float16, torch.bfloat16]
        
        # Initialize delta weight
        delta_weight = torch.zeros(
            self.out_features, self.in_features,
            device=device, 
            dtype=torch.float32 if cast_to_fp32 else dtype
        )
        
        # Sum contributions from all experts
        for i in range(self.num_experts[adapter_name]):
            weight_A = self.lora_A[adapter_name][i].weight  # [1, in_features]
            weight_B = self.lora_B[adapter_name][i].weight  # [out_features, 1]
            
            if cast_to_fp32:
                weight_A = weight_A.float()
                weight_B = weight_B.float()
            
            # AddLoRA r=1: ΔW = A⊗1 + 1⊗B
            # A contribution: column vector expanded horizontally
            a_contrib = weight_B.expand(self.out_features, self.in_features)
            # B contribution: row vector expanded vertically
            b_contrib = weight_A.expand(self.out_features, self.in_features)
            
            delta_weight += (a_contrib + b_contrib) * self.scaling[adapter_name][i]
            
        if cast_to_fp32:
            delta_weight = delta_weight.to(dtype)
            
        # Handle fan_in_fan_out
        if self.fan_in_fan_out:
            delta_weight = delta_weight.T
            
        return delta_weight
        
    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """
        Forward pass with Add-MELoRA.
        
        Computes: y = W₀x + Σ(αᵢ * (Aᵢ(1ᵀx) + 1(Bᵢx)))
        """
        previous_dtype = x.dtype
        
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            result = self.base_layer(x, *args, **kwargs)
            
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A:
                    continue
                    
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                num_experts = self.num_experts[active_adapter]
                
                x = x.to(lora_A[0].weight.dtype)
                
                # Apply all experts
                for i in range(num_experts):
                    # Apply dropout
                    x_drop = dropout(x)
                    
                    # AddLoRA r=1 forward computation
                    # A path: x -> sum -> B (broadcasts)
                    x_sum = x_drop.sum(dim=-1, keepdim=True)  # [..., 1]
                    a_contrib = lora_B[i](x_sum)  # [..., out_features]
                    
                    # B path: x -> A -> expand
                    b_x = lora_A[i](x_drop)  # [..., 1]
                    b_contrib = b_x.expand(*b_x.shape[:-1], self.out_features)
                    
                    # Add scaled contribution
                    result += (a_contrib + b_contrib) * scaling[i]
                    
        result = result.to(previous_dtype)
        return result
        
    def __repr__(self) -> str:
        rep = super().__repr__()
        return "addmelora." + rep


class Embedding(nn.Module, AddMELoraLayer):
    """
    Add-MELoRA implementation for Embedding layers.
    
    This class implements Add-MELoRA for torch.nn.Embedding layers.
    """
    
    def __init__(
        self,
        base_layer: nn.Embedding,
        adapter_name: str,
        r: List[int],
        lora_alpha: List[float],
        lora_dropout: float = 0.0,
        init_lora_weights: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        AddMELoraLayer.__init__(self, base_layer, **kwargs)
        
        self._active_adapter = adapter_name
        self.update_layer(adapter_name, r, lora_alpha, lora_dropout, init_lora_weights, **kwargs)
        
    def update_layer(
        self, 
        adapter_name: str, 
        r: List[int], 
        lora_alpha: List[float], 
        lora_dropout: float, 
        init_lora_weights: bool,
        **kwargs
    ) -> None:
        """Update layer with embedding-specific handling."""
        # Validate all ranks are 1
        if any(rank != 1 for rank in r):
            raise ValueError(f"Add-MELoRA only supports r=1. Got r={r}")
            
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        self.num_experts[adapter_name] = len(r)
        
        # Initialize dropout
        if lora_dropout > 0:
            self.lora_dropout[adapter_name] = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout[adapter_name] = nn.Identity()
            
        # Create ModuleLists for experts
        self.lora_A[adapter_name] = nn.ModuleList()
        self.lora_B[adapter_name] = nn.ModuleList()
        self.scaling[adapter_name] = []
        
        # For embedding layers, we need to handle differently
        base_layer = self.get_base_layer()
        for i, rank in enumerate(r):
            # Create embedding-compatible layers
            # A maps from embedding dimension to r=1
            lora_A = nn.Linear(base_layer.embedding_dim, 1, bias=False)
            # B maps from r=1 to embedding dimension
            lora_B = nn.Linear(1, base_layer.embedding_dim, bias=False)
            
            self.lora_A[adapter_name].append(lora_A)
            self.lora_B[adapter_name].append(lora_B)
            self.scaling[adapter_name].append(lora_alpha[i])
            
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)
            
        # Move to device
        weight = base_layer.weight
        self.to(weight.device, dtype=weight.dtype)
        
    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Forward pass for embedding layer with Add-MELoRA."""
        if self.disable_adapters:
            if self.merged:
                self.unmerge()
            result = self.base_layer(x, *args, **kwargs)
        elif self.merged:
            result = self.base_layer(x, *args, **kwargs)
        else:
            result = self.base_layer(x, *args, **kwargs)
            base_layer = self.get_base_layer()
            
            for active_adapter in self.active_adapters:
                if active_adapter not in self.lora_A:
                    continue
                    
                # For embeddings, we need a different approach
                # Get the embeddings first
                embedding_result = result.clone()
                
                lora_A = self.lora_A[active_adapter]
                lora_B = self.lora_B[active_adapter]
                dropout = self.lora_dropout[active_adapter]
                scaling = self.scaling[active_adapter]
                num_experts = self.num_experts[active_adapter]
                
                # Apply experts to the embedding output
                for i in range(num_experts):
                    # Apply dropout to embeddings
                    embed_drop = dropout(embedding_result)
                    
                    # Transform through A and B
                    # Note: This is different from Linear layer due to embedding semantics
                    temp = lora_A[i](embed_drop)  # [..., 1]
                    delta = lora_B[i](temp)  # [..., embedding_dim]
                    
                    result += delta * scaling[i]
                    
        return result
        
    def __repr__(self) -> str:
        rep = super().__repr__()
        return "addmelora." + rep


