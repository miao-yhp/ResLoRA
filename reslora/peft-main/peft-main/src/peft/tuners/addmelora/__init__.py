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

from peft.import_utils import is_bnb_4bit_available, is_bnb_available
from peft.utils import register_peft_method

from .config import AddMELoraConfig
from .layer import AddMELoraLayer, Embedding, Linear
from .model import AddMELoraModel

__all__ = [
    "AddMELoraConfig",
    "AddMELoraLayer",
    "AddMELoraModel",
    "Embedding",
    "Linear",
]

# Register Add-MELoRA as a PEFT method
register_peft_method(
    name="addmelora",  # 
    config_cls=AddMELoraConfig,
    model_cls=AddMELoraModel,
    prefix="addmelora_",  # 添加 prefix
)