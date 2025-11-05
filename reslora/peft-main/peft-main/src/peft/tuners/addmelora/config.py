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

from dataclasses import dataclass, field
from typing import List, Optional, Union

from peft.config import PeftConfig
from peft.utils import PeftType


@dataclass
class AddMELoraConfig(PeftConfig):
    """
    This is the configuration class to store the configuration of a [`AddMELoraModel`].
    
    Add-MELoRA (Additive Multi-Expert LoRA) uses multiple r=1 additive LoRA experts 
    combined through summation, similar to MELoRA but specifically designed for r=1 
    additive decomposition.
    
    Args:
        r (`List[int]`):
            List of ranks for each expert. All values must be 1 for Add-MELoRA.
        target_modules (`Optional[Union[List[str], str]]`):
            The names of the modules to apply Add-MELoRA to. If this is specified as a string,
            a regex pattern will be used to match module names.
        lora_alpha (`List[float]`):
            The alpha parameters for LoRA scaling for each expert. The length must match
            the length of `r`.
        lora_dropout (`float`):
            The dropout probability for LoRA layers.
        fan_in_fan_out (`bool`):
            Set this to True if the layer to replace stores weight like (fan_in, fan_out).
            For example, gpt-2 uses `Conv1D` which stores weights like (fan_in, fan_out) 
            and hence this should be set to `True`.
        bias (`str`):
            Bias type for Add-MELoRA. Can be 'none', 'all' or 'lora_only'. If 'all' or 
            'lora_only', the corresponding biases will be updated during training.
        modules_to_save (`Optional[List[str]]`):
            List of modules apart from Add-MELoRA layers to be set as trainable and saved 
            in the final checkpoint.
        init_lora_weights (`bool`):
            Whether to initialize the weights of the LoRA layers. Defaults to `True`.
        layers_to_transform (`Optional[Union[List[int], int]]`):
            The layer indices to transform. If specified, only the layers at these indices
            will be transformed.
        layers_pattern (`Optional[str]`):
            The layer pattern name, used only if `layers_to_transform` is different from 
            `None` and if the layer pattern is not in the common layers pattern.
        rank_pattern (`Optional[dict]`):
            The mapping from layer names or regex patterns to ranks. Not used in Add-MELoRA
            since all ranks must be 1.
        alpha_pattern (`Optional[dict]`):
            The mapping from layer names or regex patterns to alphas.
            
    Example:
        ```python
        from peft import AddMELoraConfig, get_peft_model
        
        config = AddMELoraConfig(
            r=[1, 1, 1, 1],  # 4 experts with r=1
            lora_alpha=[16, 16, 16, 16],
            target_modules=["q_proj", "v_proj"],
            lora_dropout=0.1,
        )
        model = get_peft_model(model, config)
        ```
    """
    
    r: List[int] = field(
        default_factory=lambda: [1, 1, 1, 1],
        metadata={"help": "List of ranks for each expert (all must be 1 for Add-MELoRA)"}
    )
    target_modules: Optional[Union[List[str], str]] = field(
        default=None,
        metadata={
            "help": "List of module names or regex expression of the module names to replace with Add-MELoRA."
            "For example, ['q', 'v'] or '.*decoder.*(SelfAttention|EncDecAttention).*(q|v)$'"
        }
    )
    lora_alpha: List[float] = field(
        default_factory=lambda: [16, 16, 16, 16],
        metadata={"help": "List of LoRA alpha parameters for each expert"}
    )
    lora_dropout: float = field(
        default=0.0,
        metadata={"help": "LoRA dropout probability"}
    )
    fan_in_fan_out: bool = field(
        default=False,
        metadata={"help": "Set to True if the layer to replace stores weight like (fan_in, fan_out)"}
    )
    bias: str = field(
        default="none",
        metadata={"help": "Bias type for LoRA. Can be 'none', 'all' or 'lora_only'"}
    )
    modules_to_save: Optional[List[str]] = field(
        default=None,
        metadata={
            "help": "List of modules apart from LoRA layers to be set as trainable and saved in the final checkpoint. "
            "For example, in Sequence Classification or Token Classification tasks, "
            "the final layer `classifier/score` are randomly initialized and as such need to be trainable and saved."
        }
    )
    init_lora_weights: bool = field(
        default=True,
        metadata={
            "help": (
                "Whether to initialize the weights of the LoRA layers with their default initialization. "
                "Don't change this setting, except if you know exactly what you're doing."
            )
        }
    )
    layers_to_transform: Optional[Union[List[int], int]] = field(
        default=None,
        metadata={
            "help": "The layer indices to transform. If specified, PEFT will transform only the layers at these indices."
        }
    )
    layers_pattern: Optional[str] = field(
        default=None,
        metadata={
            "help": "The layer pattern name, used only if `layers_to_transform` is not None."
        }
    )
    rank_pattern: Optional[dict] = field(
        default_factory=dict,
        metadata={
            "help": "Not used in Add-MELoRA. All ranks must be 1."
        }
    )
    alpha_pattern: Optional[dict] = field(
        default_factory=dict,
        metadata={
            "help": "The mapping from layer names or regexp expression to alphas"
        }
    )
    
    def __post_init__(self):
        self.peft_type = PeftType.ADDMELORA
        self.target_modules = (
            set(self.target_modules) if isinstance(self.target_modules, list) 
            else self.target_modules
        )
        
        # Validate that all ranks are 1
        if any(rank != 1 for rank in self.r):
            raise ValueError(
                f"Add-MELoRA only supports r=1 for each expert. Got r={self.r}. "
                "All values in the rank list must be 1."
            )
        
        # Ensure r and lora_alpha have the same length
        if len(self.r) != len(self.lora_alpha):
            raise ValueError(
                f"Length of r ({len(self.r)}) must match length of lora_alpha ({len(self.lora_alpha)}). "
                "Each expert needs both a rank and an alpha value."
            )
            
        # Store number of experts for convenience
        self.num_experts = len(self.r)