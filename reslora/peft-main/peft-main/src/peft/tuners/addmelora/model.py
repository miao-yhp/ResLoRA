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

# 在文件开头添加缺失的导入
from copy import deepcopy
from typing import Any, Dict, List, Optional, Set, Tuple, Type, Union

import torch
import torch.nn as nn
from transformers.pytorch_utils import Conv1D
from torch.nn import Conv1d, Embedding, Linear
from peft.import_utils import is_bnb_4bit_available, is_bnb_available
from peft.tuners.tuners_utils import BaseTuner, BaseTunerLayer, check_target_module_exists
from peft.utils import (
    TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING,
    ModulesToSaveWrapper,
    _freeze_adapter,
    _get_submodules,
    get_peft_model_state_dict,
    get_quantization_config,
)

from .config import AddMELoraConfig
from .layer import AddMELoraLayer, Embedding as AddMELoraEmbedding, Linear as AddMELoraLinear



class AddMELoraModel(BaseTuner):
    """
    Creates Add-MELoRA (Additive Multi-Expert LoRA) model from a pretrained model.
    
    Add-MELoRA uses multiple r=1 additive LoRA experts combined through summation,
    achieving efficient parameter adaptation with minimal overhead.
    
    Args:
        model (`torch.nn.Module`): The model to be adapted.
        config (`AddMELoraConfig`): The configuration of the Add-MELoRA model.
        adapter_name (`str`): The name of the adapter, defaults to `"default"`.
        
    Returns:
        `torch.nn.Module`: The Add-MELoRA model.
        
    Example:
        ```python
        >>> from transformers import AutoModelForCausalLM
        >>> from peft import AddMELoraConfig, get_peft_model
        
        >>> # Load base model
        >>> model = AutoModelForCausalLM.from_pretrained("gpt2")
        
        >>> # Configure Add-MELoRA
        >>> config = AddMELoraConfig(
        ...     r=[1, 1, 1, 1],  # 4 experts with r=1
        ...     lora_alpha=[16, 16, 16, 16],
        ...     target_modules=["c_attn", "c_proj"],
        ...     lora_dropout=0.1,
        ... )
        
        >>> # Create PEFT model
        >>> model = get_peft_model(model, config)
        >>> model.print_trainable_parameters()
        # trainable params: 589,824 || all params: 124,733,440 || trainable%: 0.4728
        ```
        
    **Attributes**:
        - **model** ([`~torch.nn.Module`]) -- The base model to be adapted.
        - **peft_config** ([`AddMELoraConfig`]): The configuration of the Add-MELoRA model.
    """
    
    prefix: str = "addmelora_"
    
    def __init__(self, model: nn.Module, config: AddMELoraConfig, adapter_name: str) -> None:
        super().__init__(model, config, adapter_name)
        
    def _check_new_adapter_config(self, config: AddMELoraConfig) -> None:
        """
        A helper method to check the config when a new adapter is being added.
        
        Raises:
            ValueError: If the configuration is invalid or conflicts with existing adapters.
        """
        # Check if we already have adapters with bias
        if (len(self.peft_config) > 1) and (config.bias != "none"):
            raise ValueError(
                f"{self.__class__.__name__} supports only 1 adapter with bias. "
                f"When using multiple adapters, set bias to 'none' for all adapters."
            )
    # 2. 在 model.py 的 AddMELoraModel 类中添加这些方法：
    def disable_adapter_layers(self) -> None:
        """
        禁用模型中的适配器层。
        
        禁用后，模型仅使用基础权重进行前向传播，
        忽略所有 Add-MELoRA 适配器的贡献。
        """
        for module in self.model.modules():
            if isinstance(module, (AddMELoraLayer, ModulesToSaveWrapper)):
                module.disable_adapters = True

    def enable_adapter_layers(self) -> None:
        """
        启用模型中的适配器层。
        
        启用后，模型在前向传播时使用 Add-MELoRA 适配器权重。
        这是模型创建后的默认行为。
        """
        for module in self.model.modules():
            if isinstance(module, (AddMELoraLayer, ModulesToSaveWrapper)):
                module.disable_adapters = False
    @staticmethod
    def _check_target_module_exists(config: AddMELoraConfig, key: str) -> bool:
        """Check if the target module matches the config criteria."""
        return check_target_module_exists(config, key)
        
    def _create_and_replace(
        self,
        config: AddMELoraConfig,
        adapter_name: str,
        target: nn.Module,
        target_name: str,
        parent: nn.Module,
        current_key: str,
        **optional_kwargs,
    ) -> None:
        """
        Creates and replaces the target module with Add-MELoRA module.
        
        Args:
            config: The adapter configuration
            adapter_name: Name of the adapter
            target: The module to be replaced
            target_name: Name of the target module
            parent: Parent module containing the target
            current_key: Current key in the model tree
            **optional_kwargs: Additional arguments passed to the module creation
        """
        # Avoid double wrapping
        if isinstance(target, AddMELoraLayer):
            target.update_layer(
                adapter_name=adapter_name,
                r=config.r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                init_lora_weights=config.init_lora_weights,
            )
        else:
            new_module = self._create_new_module(
                config=config,
                adapter_name=adapter_name,
                target=target,
                **optional_kwargs,
            )
            if adapter_name != self.active_adapter:
                new_module.requires_grad_(False)
            self._replace_module(parent, target_name, new_module, target)
            
    @staticmethod
    def _create_new_module(
        config: AddMELoraConfig,
        adapter_name: str,
        target: nn.Module,
        **kwargs,
    ) -> nn.Module:
        """
        Creates a new Add-MELoRA module based on the target module type.
        
        Args:
            config: Configuration for the adapter
            adapter_name: Name of the adapter
            target: Target module to be replaced
            **kwargs: Additional arguments
            
        Returns:
            The new Add-MELoRA module
            
        Raises:
            ValueError: If the target module type is not supported
        """
        # Check for quantization
        loaded_in_8bit = kwargs.pop("loaded_in_8bit", False)
        loaded_in_4bit = kwargs.pop("loaded_in_4bit", False)
        
        if loaded_in_8bit or loaded_in_4bit:
            raise ValueError(
                f"Add-MELoRA does not support 8-bit or 4-bit quantization. "
                f"Please use full precision or fp16/bf16 training."
            )
            
        # Dispatch based on module type
        if isinstance(target, Linear):
            new_module = AddMELoraLinear(
                base_layer=target,
                adapter_name=adapter_name,
                r=config.r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                fan_in_fan_out=config.fan_in_fan_out,
                init_lora_weights=config.init_lora_weights,
                **kwargs,
            )
        elif isinstance(target, Embedding):
            new_module = AddMELoraEmbedding(
                base_layer=target,
                adapter_name=adapter_name,
                r=config.r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                init_lora_weights=config.init_lora_weights,
                **kwargs,
            )
        elif isinstance(target, Conv1d):
            # For transformers Conv1D (used in GPT2)
            if not config.fan_in_fan_out:
                warnings.warn(
                    "fan_in_fan_out is set to False but the target module is `Conv1D`. "
                    "Setting fan_in_fan_out to True."
                )
                config = replace(config, fan_in_fan_out=True)
            new_module = AddMELoraLinear(
                base_layer=target,
                adapter_name=adapter_name,
                r=config.r,
                lora_alpha=config.lora_alpha,
                lora_dropout=config.lora_dropout,
                fan_in_fan_out=True,
                is_target_conv_1d_layer=True,
                init_lora_weights=config.init_lora_weights,
                **kwargs,
            )
        else:
            raise ValueError(
                f"Target module {target} is not supported. "
                f"Currently, only the following modules are supported: "
                f"`torch.nn.Linear`, `torch.nn.Conv2d` (1x1 only), "
                f"`torch.nn.Embedding`, and `transformers.Conv1D`."
            )
            
        return new_module
        
    def _mark_only_adapters_as_trainable(self, model: nn.Module) -> None:
        """
        Marks only Add-MELoRA adapter layers as trainable.
        
        Args:
            model: The model to process
        """
        # First freeze all parameters
        for n, p in model.named_parameters():
            p.requires_grad = False
            
        # Then unfreeze adapter parameters
        for module in model.modules():
            if isinstance(module, AddMELoraLayer):
                for n, p in module.named_parameters():
                    if "lora_" in n:
                        p.requires_grad = True
                        
        # Handle bias parameters based on config
        for active_adapter in self.active_adapters:
            bias = self.peft_config[active_adapter].bias
            if bias == "none":
                continue
            elif bias == "all":
                for n, p in model.named_parameters():
                    if "bias" in n:
                        p.requires_grad = True
            elif bias == "lora_only":
                for module in model.modules():
                    if isinstance(module, AddMELoraLayer) and hasattr(module.get_base_layer(), "bias"):
                        if module.get_base_layer().bias is not None:
                            module.get_base_layer().bias.requires_grad = True
            else:
                raise ValueError(f"Unknown bias configuration: {bias}")
                
    @staticmethod
    def _prepare_adapter_config(peft_config: AddMELoraConfig, model_config: dict) -> AddMELoraConfig:
        """
        Prepares the adapter configuration.
        
        Args:
            peft_config: The PEFT configuration
            model_config: The model configuration
            
        Returns:
            The prepared adapter configuration
        """
        if peft_config.target_modules is None:
            model_type = model_config.get("model_type", None)
            if model_type not in TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING:
                raise ValueError(
                    f"Please specify `target_modules` in `peft_config`. "
                    f"Model type {model_type} is not found in the default mapping."
                )
            peft_config.target_modules = set(
                TRANSFORMERS_MODELS_TO_LORA_TARGET_MODULES_MAPPING[model_type]
            )
        return peft_config
        
    def _unload_and_optionally_merge(
        self, 
        merge: bool = True,
        progressbar: bool = False,
        safe_merge: bool = False,
        adapter_names: Optional[List[str]] = None,
    ) -> nn.Module:
        """
        Unloads the adapter modules and optionally merges them into the base model.
        
        Args:
            merge: Whether to merge adapter weights into base weights
            progressbar: Whether to show a progress bar
            safe_merge: Whether to check for NaN/Inf during merge
            adapter_names: Specific adapters to merge/unload
            
        Returns:
            The base model with or without merged weights
        """
        self._unloading_checks(adapter_names)
        key_list = [key for key, _ in self.model.named_modules() if self.prefix not in key]
        desc = "Unloading " + ("and merging " if merge else "") + "Add-MELoRA layers"
        
        for key in tqdm(key_list, disable=not progressbar, desc=desc):
            try:
                parent, target, target_name = _get_submodules(self.model, key)
            except AttributeError:
                continue
                
            if hasattr(target, "base_layer"):
                if merge:
                    target.merge(safe_merge=safe_merge, adapter_names=adapter_names)
                self._replace_module(parent, target_name, target.get_base_layer(), target)
            elif isinstance(target, ModulesToSaveWrapper):
                # Handle modules_to_save
                new_module = target.modules_to_save[target.active_adapter]
                if hasattr(new_module, "base_layer"):
                    # If the module is itself an adapter layer, unload it
                    if merge:
                        new_module.merge(safe_merge=safe_merge, adapter_names=adapter_names)
                    new_module = new_module.get_base_layer()
                setattr(parent, target_name, new_module)
                
        return self.model
    def inject_adapter(self, model: nn.Module, adapter_name: str, low_cpu_mem_usage: bool = False,**kwargs):
        """
        Creates adapter layers and replaces the target modules with the adapter layers.
        This method is called under the hood by `peft.get_peft_model`.
        
        Args:
            model: The model to inject adapters into
            adapter_name: The adapter name
            low_cpu_mem_usage: Whether to use low CPU memory usage mode
        """
        peft_config = self.peft_config[adapter_name]
        # Note: model_config is only needed for _prepare_adapter_config
        model_config = getattr(model, "config", {"model_type": "custom"})
        peft_config = self._prepare_adapter_config(peft_config, model_config)
        
        is_target_modules_in_base_model = False
        key_list = [key for key, _ in model.named_modules()]
        
        # Store the low_cpu_mem_usage setting
        _low_cpu_mem_usage = low_cpu_mem_usage
        
        for key in key_list:
            # Check if target module
            if not self._check_target_module_exists(peft_config, key):
                continue
                
            is_target_modules_in_base_model = True
            parent, target, target_name = _get_submodules(model, key)
            
            optional_kwargs = {
                "loaded_in_8bit": False,
                "loaded_in_4bit": False,
            }
            
            self._create_and_replace(
                peft_config,
                adapter_name,
                target,
                target_name,
                parent,
                current_key=key,
                **optional_kwargs,
            )
            
        if not is_target_modules_in_base_model:
            raise ValueError(
                f"Target modules {peft_config.target_modules} not found in the base model. "
                f"Please check the target modules and try again."
            )
            
        self._mark_only_adapters_as_trainable(model)
        
        if self.peft_config[adapter_name].inference_mode:
            for n, p in model.named_parameters():
                if adapter_name in n:
                    p.requires_grad = False
                    
        # Handle modules_to_save if specified
        if peft_config.modules_to_save is not None:
            self._create_modules_to_save(peft_config, adapter_name)

    def _create_modules_to_save(self, peft_config, adapter_name):
        """
        Creates modules to save for the specific adapter.
        """
        for module_name in peft_config.modules_to_save:
            module = dict(self.model.named_modules()).get(module_name)
            if module is None:
                raise ValueError(f"Module {module_name} not found in the model.")
                
            if not isinstance(module, ModulesToSaveWrapper):
                new_module = ModulesToSaveWrapper(module, adapter_name)
                parent, _, target_name = _get_submodules(self.model, module_name)
                setattr(parent, target_name, new_module)

    def _unloading_checks(self, adapter_names: Optional[List[str]] = None):
        """
        A helper method to check the adapter names before unloading.
        
        Args:
            adapter_names: List of adapter names to check
        """
        if adapter_names is None:
            adapter_names = list(self.peft_config.keys())
        elif isinstance(adapter_names, str):
            adapter_names = [adapter_names]
            
        for adapter_name in adapter_names:
            if adapter_name not in list(self.peft_config.keys()):
                raise ValueError(f"Adapter {adapter_name} not found in the model.") 
            
    def merge_and_unload(
        self, 
        progressbar: bool = False, 
        safe_merge: bool = False, 
        adapter_names: Optional[List[str]] = None
    ) -> nn.Module:
        r"""
        Merges the Add-MELoRA layers into the base model and returns the base model.
        
        The behavior is the same as `unload()` but with `merge=True`.
        
        Args:
            progressbar (`bool`): 
                Whether to display a progress bar while unloading and merging
            safe_merge (`bool`):
                Whether to check for NaN/Inf in the merged weights
            adapter_names (`List[str]`, *optional*):
                List of adapter names to merge. If None, all active adapters are merged
                
        Returns:
            model ([`torch.nn.Module`]): The base model with merged Add-MELoRA weights
            
        Example:
            ```python
            >>> from transformers import AutoModelForCausalLM
            >>> from peft import PeftModel
            
            >>> base_model = AutoModelForCausalLM.from_pretrained("gpt2")
            >>> peft_model_id = "path/to/add_melora/model"
            >>> model = PeftModel.from_pretrained(base_model, peft_model_id)
            >>> merged_model = model.merge_and_unload()
            ```
        """
        return self._unload_and_optionally_merge(
            merge=True, 
            progressbar=progressbar, 
            safe_merge=safe_merge, 
            adapter_names=adapter_names
        )
        
    def unload(self) -> nn.Module:
        """
        Unloads the Add-MELoRA modules without merging the weights.
        
        This gives back the original base model without any Add-MELoRA weights applied.
        
        Returns:
            model ([`torch.nn.Module`]): The base model without Add-MELoRA weights
        """
        return self._unload_and_optionally_merge(merge=False)
        
    def add_weighted_adapter(self, *args, **kwargs) -> None:
        """Add-MELoRA does not support weighted adapters."""
        raise NotImplementedError(
            f"Add-MELoRA does not support weighted adapters. "
            f"Use standard adapter operations instead."
        )
    @property
    def active_adapter(self) -> Union[str, List[str]]:
        """
        Get the active adapter.
        """
        if hasattr(self, "_active_adapter"):
            return self._active_adapter
        # Return first adapter as default
        return list(self.peft_config.keys())[0] if self.peft_config else None

    @active_adapter.setter  
    def active_adapter(self, adapter_name: Union[str, List[str]]) -> None:
        """
        Set the active adapter.
        """
        if isinstance(adapter_name, str):
            adapter_name = [adapter_name]
        self._active_adapter = adapter_name

    def _replace_module(self, parent, child_name, new_module, child):
        """
        Replace a module in the parent module with a new module.
        
        Args:
            parent: Parent module
            child_name: Name of the child module to replace
            new_module: New module to replace with
            child: Original child module (for reference)
        """
        setattr(parent, child_name, new_module)
        # Important: Also update the modules dict if needed
        if hasattr(parent, '_modules'):
            parent._modules[child_name] = new_module
    
    # 在 AddMELoraModel 类中添加这些方法（在 _replace_module 方法之后）：

    def set_adapter(self, adapter_name: Union[str, List[str]]) -> None:
        """
        Set the active adapter(s).
        
        Args:
            adapter_name: Name of the adapter(s) to set as active.
                        Can be a string or a list of strings.
        """
        if isinstance(adapter_name, str):
            adapter_name = [adapter_name]
            
        # Validate adapter names
        for name in adapter_name:
            if name not in self.peft_config:
                raise ValueError(f"Adapter '{name}' not found in the model.")
        
        # Set active adapters
        self.active_adapter = adapter_name
        self._set_adapter_layers(adapter_name)

    def _set_adapter_layers(self, enabled: Union[bool, str, List[str]]) -> None:
        """
        Set the active adapter for all AddMELoraLayer layers.
        
        Args:
            enabled: Adapter name(s) to enable, or False to disable all adapters
        """
        if enabled is True:
            enabled = self.active_adapter
        elif enabled is False:
            enabled = []
        elif isinstance(enabled, str):
            enabled = [enabled]
            
        for module in self.model.modules():
            if isinstance(module, AddMELoraLayer):
                module.set_adapter(enabled)

    @property
    def active_adapters(self) -> List[str]:
        """
        Get the active adapters.
        
        Returns:
            List of active adapter names
        """
        if hasattr(self, "active_adapter"):
            if isinstance(self.active_adapter, str):
                return [self.active_adapter]
            return self.active_adapter
        return []

    def get_adapter_state_dict(self, adapter_name: Optional[str] = None) -> Dict[str, torch.Tensor]:
        """
        Get the state dict of the adapter.
        
        Args:
            adapter_name: Name of the adapter. If None, use the active adapter.
            
        Returns:
            State dict of the adapter
        """
        if adapter_name is None:
            adapter_name = self.active_adapter
            if isinstance(adapter_name, list):
                adapter_name = adapter_name[0]
                
        adapter_state_dict = {}
        for name, param in self.named_parameters():
            if adapter_name in name and param.requires_grad:
                adapter_state_dict[name] = param.data
                
        return adapter_state_dict

    def merge_adapter(self, adapter_names: Optional[List[str]] = None, safe_merge: bool = False) -> None:
        """
        Merge adapter weights into base model weights.
        
        Args:
            adapter_names: List of adapter names to merge. If None, merge all active adapters.
            safe_merge: If True, check for NaN/Inf during merge
        """
        for module in self.model.modules():
            if isinstance(module, AddMELoraLayer):
                module.merge(safe_merge=safe_merge, adapter_names=adapter_names)

    def unmerge_adapter(self) -> None:
        """
        Unmerge all merged adapters from base model weights.
        """
        for module in self.model.modules():
            if isinstance(module, AddMELoraLayer):
                module.unmerge()