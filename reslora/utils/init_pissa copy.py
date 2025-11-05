# init_pissa.py 修改版本
import torch
import os
import json
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, AutoModelForCausalLM
import argparse

# 导入自定义类
try:
    from adaptive_lora_config import AdaptiveLoraConfig
    from adaptive_peft_utils import get_adaptive_peft_model
    ADAPTIVE_AVAILABLE = True
except ImportError:
    ADAPTIVE_AVAILABLE = False
    print("Warning: Adaptive modules not found, using standard PiSSA")

parser = argparse.ArgumentParser(description="Separate the principal singular value and singular vectors from base model")
# 原有参数
parser.add_argument("--base_model_path", type=str, required=True)
parser.add_argument("--output_dir", type=str, required=True)
parser.add_argument("--bits", type=str, default="bf16", choices=["bf16", "fp16", "fp32"])
parser.add_argument("--init_weights", type=str, default="pissa")
parser.add_argument("--lora_r", type=int, default=128)
parser.add_argument("--lora_alpha", type=int, default=128)
parser.add_argument("--lora_dropout", type=float, default=0)
parser.add_argument('--target_modules', nargs='+', required=True)

# 新增自适应参数
parser.add_argument("--use_adaptive", action="store_true", help="Use adaptive configuration")
parser.add_argument("--rank_pattern", type=str, default="constant", choices=["constant", "linear", "exponential", "custom"])
parser.add_argument("--rank_start", type=int, default=None)
parser.add_argument("--rank_end", type=int, default=None)
parser.add_argument("--layer_ranks", type=str, default=None, help='JSON string e.g. {"0": 128, "15": 64}')
parser.add_argument("--init_pattern", type=str, default="uniform", choices=["uniform", "alternating", "custom"])
parser.add_argument("--pissa_layers", type=str, default=None, help="Comma-separated layer indices")
parser.add_argument("--freeze_A", action="store_true", help="Freeze lora_A parameters")
parser.add_argument("--freeze_A_layers", type=str, default=None, help="Comma-separated layers to freeze")

script_args = parser.parse_args()
print(script_args)

# 加载模型
model = AutoModelForCausalLM.from_pretrained(
    script_args.base_model_path,
    torch_dtype=(
        torch.float16 if script_args.bits == "fp16"
        else (torch.bfloat16 if script_args.bits == "bf16" else torch.float32)
    ),
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained(script_args.base_model_path)
tokenizer.pad_token_id = tokenizer.eos_token_id

# 创建配置
if script_args.use_adaptive and ADAPTIVE_AVAILABLE:
    print("Using Adaptive PiSSA configuration")
    
    # 解析自定义参数
    layer_ranks = None
    if script_args.layer_ranks:
        layer_ranks = {int(k): v for k, v in json.loads(script_args.layer_ranks).items()}
    
    pissa_layers = None
    if script_args.pissa_layers:
        pissa_layers = [int(x) for x in script_args.pissa_layers.split(',')]
    
    freeze_A_layers = None
    if script_args.freeze_A_layers:
        freeze_A_layers = [int(x) for x in script_args.freeze_A_layers.split(',')]
    
    # 创建自适应配置
    lora_config = AdaptiveLoraConfig(
        r=script_args.lora_r,
        lora_alpha=script_args.lora_alpha,
        init_lora_weights=True if script_args.init_weights=="True" else script_args.init_weights,
        lora_dropout=script_args.lora_dropout,
        target_modules=script_args.target_modules,
        # 自适应参数
        rank_pattern=script_args.rank_pattern,
        rank_start=script_args.rank_start or script_args.lora_r,
        rank_end=script_args.rank_end or script_args.lora_r,
        layer_ranks=layer_ranks,
        init_pattern=script_args.init_pattern,
        pissa_layers=pissa_layers,
        freeze_A=script_args.freeze_A,
        freeze_A_layers=freeze_A_layers,
    )
    
    # 使用自定义函数创建模型
    peft_model = get_adaptive_peft_model(model, lora_config)
    
    # 保存配置信息
    adaptive_info = {
        "use_adaptive": True,
        "rank_pattern": script_args.rank_pattern,
        "rank_start": script_args.rank_start,
        "rank_end": script_args.rank_end,
        "layer_ranks": layer_ranks,
        "init_pattern": script_args.init_pattern,
        "pissa_layers": pissa_layers,
        "freeze_A": script_args.freeze_A,
        "freeze_A_layers": freeze_A_layers,
    }
    
    # 打印层级信息
    print("\nLayer-wise configuration:")
    for name, module in peft_model.named_modules():
        if hasattr(module, 'r') and hasattr(module, 'lora_A'):
            print(f"{name}: rank={module.r}, freeze_A={not module.lora_A[adapter_name].requires_grad}")
    
else:
    print("Using standard PiSSA configuration")
    # 标准流程
    lora_config = LoraConfig(
        r=script_args.lora_r,
        lora_alpha=script_args.lora_alpha,
        init_lora_weights=True if script_args.init_weights=="True" else script_args.init_weights,
        lora_dropout=script_args.lora_dropout,
        target_modules=script_args.target_modules,
    )
    peft_model = get_peft_model(model, lora_config)
    adaptive_info = None

# 保存 PiSSA 模块
peft_model.peft_config["default"].init_lora_weights = True
adapter_path = os.path.join(script_args.output_dir, "pissa_init")
peft_model.save_pretrained(adapter_path)

# 如果使用自适应配置，保存额外信息
if adaptive_info:
    with open(os.path.join(adapter_path, "adaptive_config.json"), "w") as f:
        json.dump(adaptive_info, f, indent=2)

# 保存残差模型
peft_model = peft_model.unload()
peft_model.save_pretrained(script_args.output_dir)

# 保存tokenizer
tokenizer.save_pretrained(script_args.output_dir)