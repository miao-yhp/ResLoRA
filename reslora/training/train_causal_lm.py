import copy
import json
import random
from dataclasses import dataclass, field
from typing import Optional, Dict, Sequence, List
import logging
import os
import shutil

import torch
import torch.distributed
import transformers
from transformers import Trainer, BitsAndBytesConfig
from datasets import load_dataset, concatenate_datasets
import datasets
import numpy as np
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training, PeftModel, LoraRuntimeConfig
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

if os.environ.get("RESLORA_DISABLE_DEEPSPEED_IMPORT") == "1":
    # Accelerate otherwise imports an installed but unused DeepSpeed package,
    # which requires a CUDA toolkit even for ordinary single-GPU training.
    import accelerate.utils.other as accelerate_other

    accelerate_other.is_deepspeed_available = lambda: False

IGNORE_INDEX = -100
logger = logging.getLogger(__name__)


PROMPT = (
        "Below is an instruction that describes a task. "
        "Write a response that appropriately completes the request.\n\n"
        "### Instruction:\n{instruction}\n\n### Response:"
    )

DORA_PROMPT = (
    "Below is an instruction that describes a task. Write a response that appropriately completes the request. \n\n"
    "                ### Instruction:\n"
    "                {instruction}\n\n"
    "                ### Response:\n"
    "                "
)

DORA_PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "                ### Instruction:\n"
    "                {instruction}\n\n"
    "                ### Input:\n"
    "                {input_text}\n\n"
    "                ### Response:\n"
    "                "
)

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    # Base model or residual model setting
    model_name_or_path: Optional[str] = field(default="meta-llama/Llama-2-7b-chat-hf")
    attn_implementation : Optional[str] = field(default="flash_attention_2")
    # Lora or PiSSA setting
    full_finetune : Optional[bool] = field(default=False)
    adapter_name_or_path: Optional[str] = field(default=None,metadata={"help": ("Pre-initialized PiSSA adapter path; when this is not None, the following arguments are ignored."),},)
    init_weights: str = field(
        default="true",
        metadata={
            "help": (
                "Adapter initialization: true/false for standard PEFT behavior, reslora_zero for zero-initialized "
                "ResLoRA factors, reslora_both_nonzero for matched nonzero ResLoRA factors, or a named PEFT "
                "initializer such as pissa or pissa_niter_16."
            )
        },
    )
    use_dora : Optional[bool] = field(default=False)
    use_rslora: Optional[bool] = field(
        default=False,
        metadata={"help": "Enable Rank-Stabilized LoRA (RSLoRA)"}
    )#111111
    target_modules : Optional[str] = field(default="q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj")
    lora_rank : Optional[int] = field(default=8)
    lora_alpha : Optional[float] = field(default=32.)
    lora_dropout : Optional[float] = field(default=0.,metadata={"help": ("Must be set to 0 when using PiSSA."),},)
    # Quantization setting
    bits: int = field(default=16,metadata={"help": "How many bits to use."})
    double_quant: bool = field(default=True,metadata={"help": "Compress the quantization statistics through double quantization."})
    quant_type: str = field(default="nf4",metadata={"help": "Quantization data type to use. Should be one of `fp4` or `nf4`."})
    # DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})
    sub_task: List[str] = field(default=None)
    dataset_split: str = field(default="train", metadata={"help": "(`['train', 'test', 'eval']`):"})
    dataset_field: List[str] = field(default=None, metadata={"help": "Fields of dataset input and output."})
    shuffle_dataset : Optional[bool] = field(default=False)
    preprocessing_num_workers: int = field(default=32)
    prompt_style: str = field(
        default="instruction",
        metadata={"help": "Prompt template: instruction or dora_commonsense."},
    )
    train_on_inputs: bool = field(
        default=False,
        metadata={"help": "Include prompt tokens in the language-modeling loss."},
    )
    validation_set_size: int = field(
        default=0,
        metadata={"help": "Number of training examples reserved for validation."},
    )
    validation_seed: int = field(
        default=42,
        metadata={"help": "Fixed seed used to create the validation split."},
    )
    tokenizer_padding_side: str = field(default="right")
    tokenizer_use_fast: bool = field(default=True)
    tokenizer_pad_token_id: int = field(
        default=-1,
        metadata={"help": "Override the tokenizer pad token id; -1 keeps the tokenizer default."},
    )
    # TrainingArguments
    optim: str = field(default="adamw_torch")
    model_max_length: int = field(default=512,metadata={"help": "Maximum sequence length. Sequences will be right padded (and possibly truncated)."},)
    merge : Optional[bool] = field(default=False,metadata={"help": "Merge the PiSSA adapter to the residual model or LoRA to the base model"},)
    # ResLoRA setting - 新增参数
    use_reslora: Optional[bool] = field(
        default=False,
        metadata={
            "help": (
                "Enable the ResLoRA reparameterization. When enabled, the adapter update is the "
                "structured sum B P + Q A rather than the standard multiplicative LoRA update B A."
            )
        }
    )
    reslora_mode: Optional[str] = field(
        default="BI+IA",
        metadata={
            "help": (
                "The mode for ResLoRA. Options are: "
                "'BI+IA': Full ResLoRA with both B·I_row and I_col·A terms (default), "
                "'BI': Only the B·I_row term, "
                "'IA': Only the I_col·A term"
            )
        }
    )
    projection_init: Optional[str] = field(
        default="identity",
        metadata={
            "help": (
                "Initialization mode for the I matrices in ResLoRA. Options are: "
                "'identity': Use block identity matrices (default), "
                "'random': Use random initialization"
            )
        }
    )
    projection_scale: Optional[float] = field(
        default=1.0,
        metadata={
            "help": (
                "Scaling factor for the I matrices in ResLoRA. Default is 1.0. "
                "For identity initialization, this scales the 1s in the identity matrix. "
                "For random initialization, this scales the random values."
            )
        }
    )
    factor_init_mode: str = field(
        default="standard",
        metadata={"help": "standard, reverse, both_nonzero, or centered for multiplicative LoRA."},
    )
    factor_init_scale: float = field(
        default=0.1,
        metadata={"help": "Initialization scale for both_nonzero and centered LoRA."},
    )
    revision_metrics_steps: int = field(
        default=0,
        metadata={"help": "Write adapter-specific gradient diagnostics every N optimizer steps; 0 disables it."},
    )


class AdapterDiagnosticsCallback(transformers.TrainerCallback):
    def __init__(self, output_dir: str, interval: int):
        self.output_path = os.path.join(output_dir, "adapter_diagnostics.jsonl")
        self.interval = interval

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        step = state.global_step + 1
        if (
            model is None
            or self.interval <= 0
            or (step != 1 and step % self.interval != 0)
            or not args.should_save
        ):
            return control

        stats = {
            "step": step,
            "grad_a_sq": 0.0,
            "grad_b_sq": 0.0,
            "param_a_sq": 0.0,
            "param_b_sq": 0.0,
            "numel_a": 0,
            "numel_b": 0,
        }
        for name, parameter in model.named_parameters():
            if ".lora_A." in name:
                stats["param_a_sq"] += parameter.detach().float().pow(2).sum().item()
                stats["numel_a"] += parameter.numel()
                if parameter.grad is not None:
                    stats["grad_a_sq"] += parameter.grad.detach().float().pow(2).sum().item()
            elif ".lora_B." in name:
                stats["param_b_sq"] += parameter.detach().float().pow(2).sum().item()
                stats["numel_b"] += parameter.numel()
                if parameter.grad is not None:
                    stats["grad_b_sq"] += parameter.grad.detach().float().pow(2).sum().item()

        for key in ["grad_a", "grad_b", "param_a", "param_b"]:
            stats[f"{key}_norm"] = stats.pop(f"{key}_sq") ** 0.5
            count = stats["numel_a"] if key.endswith("a") else stats["numel_b"]
            stats[f"{key}_rms"] = stats[f"{key}_norm"] / max(count, 1) ** 0.5

        os.makedirs(args.output_dir, exist_ok=True)
        with open(self.output_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(stats) + "\n")
        return control

class SavePeftModelCallback(transformers.TrainerCallback):
    @staticmethod
    def save_reslora_projections(model, output_dir: str) -> None:
        """Persist fixed ResLoRA projections for reproducible geometry audits."""
        projection_state = {
            name: parameter.detach().cpu().contiguous()
            for name, parameter in model.named_parameters()
            if ".reslora_I_row." in name or ".reslora_I_col." in name
        }
        if not projection_state:
            return
        from safetensors.torch import save_file

        save_file(
            projection_state,
            os.path.join(output_dir, "reslora_projection.safetensors"),
            metadata={
                "format": "reslora_fixed_projection_v1",
                "tensor_count": str(len(projection_state)),
            },
        )

    def save_model(self, args, state, kwargs, final=False):
        logger.info('Saving PEFT checkpoint...')
        if final:
            peft_model_path = os.path.join(args.output_dir, "final_adapter")
        else:
            checkpoint_folder = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")
            peft_model_path = os.path.join(checkpoint_folder, "adapter_model")

        kwargs["model"].save_pretrained(peft_model_path)
        self.save_reslora_projections(kwargs["model"], peft_model_path)
        kwargs["tokenizer"].save_pretrained(peft_model_path)

    def on_save(self, args, state, control, **kwargs):
        self.save_model(args, state, kwargs)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        def touch(fname, times=None):
            with open(fname, 'a'):
                os.utime(fname, times)

        best_adapter = None
        if state.best_model_checkpoint:
            candidate = os.path.join(state.best_model_checkpoint, "adapter_model")
            if os.path.isdir(candidate):
                best_adapter = candidate

        if best_adapter is not None:
            final_adapter = os.path.join(args.output_dir, "final_adapter")
            shutil.copytree(best_adapter, final_adapter, dirs_exist_ok=True)
        else:
            self.save_model(args, state, kwargs, final=True)
        touch(os.path.join(args.output_dir, 'completed'))

def get_last_checkpoint(checkpoint_dir):
    if os.path.isdir(checkpoint_dir):
        is_completed = os.path.exists(os.path.join(checkpoint_dir, 'completed'))
        if is_completed: return None # already finished
        max_step = 0
        for filename in os.listdir(checkpoint_dir):
            if os.path.isdir(os.path.join(checkpoint_dir, filename)) and filename.startswith(PREFIX_CHECKPOINT_DIR):
                max_step = max(max_step, int(filename.replace(PREFIX_CHECKPOINT_DIR + '-', '')))
        if max_step == 0: return None
        latest_ckpt_dir = os.path.join(checkpoint_dir, f'{PREFIX_CHECKPOINT_DIR}-{max_step}')
        logger.info(f"Found a previous checkpoint at: {checkpoint_dir}")
        return latest_ckpt_dir
    return None # first training

def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """Collects the state dict and dump to disk."""
    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def _tokenize_fn(strings: Sequence[str], tokenizer: transformers.PreTrainedTokenizer) -> Dict:
    """Tokenize a list of strings."""
    tokenized_list = [tokenizer(text, max_length=tokenizer.model_max_length,truncation=True,)for text in strings]
    input_ids = labels = [np.array(tokenized.input_ids) for tokenized in tokenized_list]
    input_ids_lens = labels_lens = [len(tokenized.input_ids) for tokenized in tokenized_list]

    return dict(
        input_ids=input_ids,
        labels=labels,
        input_ids_lens=input_ids_lens,
        labels_lens=labels_lens,
    )


def preprocess(
    sources: Sequence[str],
    targets: Sequence[str],
    tokenizer: transformers.PreTrainedTokenizer,
    train_on_inputs: bool = False,
) -> Dict:
    """Preprocess the data by tokenizing."""
    examples = [s + t for s, t in zip(sources, targets)]
    examples_tokenized, sources_tokenized = [_tokenize_fn(strings, tokenizer) for strings in (examples, sources)]
    input_ids = examples_tokenized["input_ids"]
    labels = copy.deepcopy(input_ids)
    if not train_on_inputs:
        for label, source_len in zip(labels, sources_tokenized["input_ids_lens"]):
            label[:source_len] = IGNORE_INDEX
    return dict(input_ids=input_ids, labels=labels)

@dataclass
class DataCollatorForSupervisedDataset(object):
    """Collate examples for supervised fine-tuning."""
    tokenizer: transformers.PreTrainedTokenizer

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        input_ids, labels = tuple([instance[key] for instance in instances] for key in ("input_ids", "labels"))
        input_ids = [torch.tensor(x) for x in input_ids]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        labels = [torch.tensor(x) for x in labels]
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=IGNORE_INDEX)

        return dict(
            input_ids=input_ids,
            labels=labels,
            attention_mask=input_ids.ne(self.tokenizer.pad_token_id),
        )

def _format_prompt(instruction: str, input_text: str, prompt_style: str) -> str:
    if prompt_style == "instruction":
        return PROMPT.format_map(dict(instruction=instruction))
    if prompt_style == "dora_commonsense":
        template = DORA_PROMPT_WITH_INPUT if input_text else DORA_PROMPT
        return template.format(instruction=instruction, input_text=input_text)
    raise ValueError(f"Unsupported prompt_style: {prompt_style}")


def train_tokenize_function(examples, tokenizer, dataset_fields, prompt_style, train_on_inputs):
    if len(dataset_fields) not in [2, 3]:
        raise ValueError("dataset_field must contain query/response or query/input/response fields")
    query = dataset_fields[0]
    response = dataset_fields[-1]
    inputs = examples[dataset_fields[1]] if len(dataset_fields) == 3 else [""] * len(examples[query])
    sources = [
        _format_prompt(instruction, input_text or "", prompt_style)
        for instruction, input_text in zip(examples[query], inputs)
    ]
    if prompt_style == "dora_commonsense":
        targets = [f"{output}{tokenizer.eos_token}" for output in examples[response]]
    else:
        targets = [f"{output}\n{tokenizer.eos_token}" for output in examples[response]]
    data_dict = preprocess(sources, targets, tokenizer, train_on_inputs=train_on_inputs)
    return data_dict

def build_model(script_args, checkpoint_dir):
    if script_args.full_finetune:
        assert script_args.bits in [16, 32]
    compute_dtype = (
        torch.bfloat16
        if script_args.bf16
        else torch.float16
        if script_args.fp16
        else torch.float32
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        script_args.model_name_or_path,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=script_args.bits == 4,
            load_in_8bit=script_args.bits == 8,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=False,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=script_args.double_quant,
            bnb_4bit_quant_type=script_args.quant_type,
        ) if script_args.bits in [4, 8] else None,
        torch_dtype=compute_dtype,
        trust_remote_code=True,
    )
    setattr(model, 'model_parallel', True)
    setattr(model, 'is_parallelizable', True)
    # Tokenizer

    if not script_args.full_finetune:
        if script_args.bits < 16:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=script_args.gradient_checkpointing)
        elif script_args.gradient_checkpointing:
            model.enable_input_require_grads()

        if checkpoint_dir is not None:
            logger.info(f"Loading adapters from {checkpoint_dir}.")
            adapter_checkpoint_dir = os.path.join(checkpoint_dir, "adapter_model")
            if not os.path.exists(os.path.join(adapter_checkpoint_dir, "adapter_config.json")):
                adapter_checkpoint_dir = checkpoint_dir
            model = PeftModel.from_pretrained(model, adapter_checkpoint_dir, is_trainable=True)
        elif script_args.adapter_name_or_path is not None:
            logger.info(f"Initilize LoRA/PiSSA/CLOVER adapters from {script_args.model_name_or_path}/{script_args.adapter_name_or_path}.")
            model = PeftModel.from_pretrained(model, script_args.model_name_or_path, subfolder = script_args.adapter_name_or_path, is_trainable=True)
        else:
            logger.info(f'Init LoRA/PiSSA modules...')
            init_weights = script_args.init_weights
            if isinstance(init_weights, str):
                normalized_init = init_weights.lower()
                if normalized_init in ["true", "1", "yes"]:
                    init_weights = True
                elif normalized_init in ["false", "0", "no"]:
                    init_weights = False

            peft_config = LoraConfig(
                use_dora=script_args.use_dora,
                use_rslora=script_args.use_rslora,
                runtime_config=LoraRuntimeConfig(ephemeral_gpu_offload=script_args.use_dora),
                task_type=TaskType.CAUSAL_LM,
                target_modules=script_args.target_modules.split(','),
                inference_mode=False,
                r=script_args.lora_rank,
                lora_alpha=script_args.lora_alpha,
                lora_dropout=script_args.lora_dropout,
                init_lora_weights=init_weights,
                use_reslora=script_args.use_reslora,#
                reslora_mode=script_args.reslora_mode,#
                projection_init=script_args.projection_init,#
                projection_scale=script_args.projection_scale,#
                factor_init_mode=script_args.factor_init_mode,
                factor_init_scale=script_args.factor_init_scale,

            )
            model = get_peft_model(model, peft_config)

    for name, module in model.named_modules():
        if 'norm' in name or 'gate' in name:
            module = module.to(torch.float32)
    return model

def train():
    parser = transformers.HfArgumentParser(TrainingArguments)
    script_args = parser.parse_args_into_dataclasses()[0]
    transformers.set_seed(script_args.seed)
    log_level = script_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()

    if script_args.local_rank == 0:
        logger.info('='*100)
        logger.info(script_args)

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        script_args.model_name_or_path,
        model_max_length=script_args.model_max_length,
        padding_side=script_args.tokenizer_padding_side,
        use_fast=script_args.tokenizer_use_fast,
        trust_remote_code=True
    )
    if script_args.tokenizer_pad_token_id >= 0:
        tokenizer.pad_token_id = script_args.tokenizer_pad_token_id
    elif tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if script_args.local_rank == 0:
        logger.info("Load tokenizer from {} over.".format(script_args.model_name_or_path))

    resume_from_checkpoint_dir = get_last_checkpoint(script_args.output_dir)
    model = build_model(script_args, resume_from_checkpoint_dir)

    if script_args.local_rank in [-1, 0]:
        os.makedirs(script_args.output_dir, exist_ok=True)
        metadata = script_args.to_dict()
        metadata["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        metadata["total_parameters"] = sum(p.numel() for p in model.parameters())
        with open(os.path.join(script_args.output_dir, "revision_config.json"), "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, sort_keys=True)

    all_training_dataset = []
    for task in script_args.sub_task:
        if ":" in task: # e.g. math:500, gsm8k:100
            cur_task, num_split = task.split(":")
            cur_split = f"{script_args.dataset_split}[:{num_split}]"
        else:
            cur_task, cur_split = task, script_args.dataset_split

        if os.path.isfile(script_args.data_path):
            if len(script_args.sub_task) != 1:
                raise ValueError("A local JSON data_path supports exactly one sub_task")
            ds = load_dataset("json", data_files=script_args.data_path, split=cur_split)
        else:
            ds = load_dataset(script_args.data_path, data_dir=cur_task, split=cur_split)
        if script_args.local_rank == 0:
            print(f"{script_args.data_path}/{cur_task}/{cur_split}/{ds.num_rows}")
            for k,v in ds[0].items():
                print("-"*100)
                print(k,end=':\t')
                print(v)
            print("+"*100)
        all_training_dataset.append(ds)

    raw_train_datasets = concatenate_datasets(all_training_dataset)
    raw_eval_datasets = None
    if script_args.validation_set_size > 0:
        split_datasets = raw_train_datasets.train_test_split(
            test_size=script_args.validation_set_size,
            shuffle=True,
            seed=script_args.validation_seed,
        )
        raw_train_datasets = split_datasets["train"]
        raw_eval_datasets = split_datasets["test"]
    if script_args.shuffle_dataset:
        if script_args.local_rank == 0:
            print(f"Shuffle dataset with seed={script_args.seed}")
        raw_train_datasets = raw_train_datasets.shuffle(seed=script_args.seed)

    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    if distributed and script_args.local_rank > 0:
        torch.distributed.barrier()

    def tokenize_dataset(raw_dataset, description):
        return raw_dataset.map(
            train_tokenize_function,
            batched=True,
            batch_size=3000,
            num_proc=script_args.preprocessing_num_workers,
            remove_columns=raw_dataset.column_names,
            load_from_cache_file=True,
            desc=description,
            fn_kwargs={
                "tokenizer": tokenizer,
                "dataset_fields": script_args.dataset_field,
                "prompt_style": script_args.prompt_style,
                "train_on_inputs": script_args.train_on_inputs,
            },
        )

    train_dataset = tokenize_dataset(raw_train_datasets, "Running tokenizer on train dataset")
    eval_dataset = (
        tokenize_dataset(raw_eval_datasets, "Running tokenizer on validation dataset")
        if raw_eval_datasets is not None
        else None
    )


    if distributed and script_args.local_rank == 0:
        torch.distributed.barrier()
    if script_args.local_rank in [-1, 0]:
        print(model)
        logger.info("Training dataset samples: %d", len(train_dataset))
        if eval_dataset is not None:
            logger.info("Validation dataset samples: %d", len(eval_dataset))
        for index in random.sample(range(len(train_dataset)), 3):
            logger.info(f"Sample {index} of the training set: {train_dataset[index]['input_ids']}, {train_dataset[index]['labels']}.")
            logger.info(f"Sample {index} of the training set: {tokenizer.decode(list(train_dataset[index]['input_ids']))}.")

    data_collator = DataCollatorForSupervisedDataset(tokenizer=tokenizer)
    data_module = dict(train_dataset=train_dataset, eval_dataset=eval_dataset, data_collator=data_collator)

    trainer = Trainer(model=model, tokenizer=tokenizer, args=script_args, **data_module)
    if script_args.revision_metrics_steps > 0:
        trainer.add_callback(AdapterDiagnosticsCallback(script_args.output_dir, script_args.revision_metrics_steps))
    if not script_args.full_finetune:
        trainer.add_callback(SavePeftModelCallback)
    trainer.train(resume_from_checkpoint = resume_from_checkpoint_dir)
    trainer.save_state()
    if not script_args.full_finetune and script_args.merge:
        model = model.merge_and_unload()
        model.save_pretrained(script_args.output_dir)
        tokenizer.save_pretrained(script_args.output_dir)
    if script_args.full_finetune:
        safe_save_model_for_hf_trainer(trainer=trainer, output_dir=script_args.output_dir)


if __name__ == "__main__":
    train()
