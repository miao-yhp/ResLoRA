import copy
import random
from dataclasses import dataclass, field
from typing import Optional, Dict, Sequence, List
import logging
import os

import torch
import torch.distributed
import transformers
from transformers import Trainer, BitsAndBytesConfig, AutoConfig, Seq2SeqTrainer, Seq2SeqTrainingArguments
from datasets import load_dataset, concatenate_datasets
import datasets
import numpy as np
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training, PeftModel
from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR
from sklearn.metrics import matthews_corrcoef, accuracy_score, f1_score
from scipy.stats import pearsonr, spearmanr

# Configure mirror for Hugging Face
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

IGNORE_INDEX = -100
logger = logging.getLogger(__name__)

# GLUE task configurations
TASK_TO_KEYS = {
    "cola": ("sentence", None),
    "mnli": ("premise", "hypothesis"),
    "mrpc": ("sentence1", "sentence2"),
    "qnli": ("question", "sentence"),
    "qqp": ("question1", "question2"),
    "rte": ("sentence1", "sentence2"),
    "sst2": ("sentence", None),
    "stsb": ("sentence1", "sentence2"),
    "wnli": ("sentence1", "sentence2"),
}

# 修改为与LoftQ一致的评估指标
GLUE_METRICS = {
    #"cola": "matthews_correlation",
    "cola": "accuracy",
    "mnli": "accuracy",
    "mrpc": "f1",  # 改为f1
    "qnli": "accuracy", 
    "qqp": "f1",   # 改为f1
    "rte": "accuracy",
    "sst2": "accuracy",
    "stsb": "combined_score",  # 改为combined_score
    "wnli": "accuracy"
}

# T5的标签映射
T5_LABEL_TOKEN_MAPPING = {
    "mnli": {0: "entailment", 1: "neutral", 2: "contradiction"},
    "sst2": {0: "negative", 1: "positive"},
    "cola": {0: "unacceptable", 1: "acceptable"},
    "qnli": {0: "entailment", 1: "not_entailment"},
    "mrpc": {0: "not_equivalent", 1: "equivalent"},
    "rte": {0: "entailment", 1: "not_entailment"},
    "wnli": {0: "not_entailment", 1: "entailment"},
    "qqp": {0: "not_duplicate", 1: "duplicate"}
}

@dataclass
class TrainingArguments(transformers.TrainingArguments):
    # Base model setting
    model_name_or_path: Optional[str] = field(default="microsoft/deberta-v3-base")
    attn_implementation : Optional[str] = field(default=None)
    
    # LoRA setting - 基于PiSSA论文的配置
    full_finetune : Optional[bool] = field(default=False)
    adapter_name_or_path: Optional[str] = field(default=None)
    use_dora : Optional[bool] = field(default=False)
    target_modules : Optional[str] = field(default="query_proj,key_proj,value_proj,dense")
    lora_rank : Optional[int] = field(default=8)  # PiSSA使用8
    lora_alpha : Optional[float] = field(default=8.)  # 默认与rank相同
    lora_dropout : Optional[float] = field(default=0.0)  # PiSSA使用0
    use_additive: Optional[bool] = field(default=False)
    
    # Quantization setting
    bits: int = field(default=16)
    double_quant: bool = field(default=True)
    quant_type: str = field(default="nf4")
    
    # GLUE specific
    task_name: str = field(default=None, metadata={"help": "The name of the GLUE task to train on."})
    max_seq_length: int = field(default=512)
    pad_to_max_length: bool = field(default=True)  # 使用静态padding
    
    # Training - 基于PiSSA论文的默认值
    optim: str = field(default="adamw_torch")
    eval_strategy: str = field(default="epoch")
    save_strategy: str = field(default="epoch")
    metric_for_best_model: Optional[str] = field(default=None)
    load_best_model_at_end: bool = field(default=True)
    warmup_ratio: float = field(default=0.03)  # 使用0.03
    weight_decay: float = field(default=0.0)  # 改为0.0
    merge : Optional[bool] = field(default=False)
    additive_mode: Optional[str] = field(
        default="BI+IA",
        metadata={
            "help": (
                "The mode for AddLoRA. Options are: "
                "'BI+IA': Full AddLoRA with both B·I_row and I_col·A terms (default), "
                "'BI': Only the B·I_row term, "
                "'IA': Only the I_col·A term"
            )
        }
    )
    i_init_mode: Optional[str] = field(
        default="identity",
        metadata={
            "help": (
                "Initialization mode for the I matrices in AddLoRA. Options are: "
                "'identity': Use block identity matrices (default), "
                "'random': Use random initialization"
            )
        }
    )
    i_scale: Optional[float] = field(
        default=1.0,
        metadata={
            "help": (
                "Scaling factor for the I matrices in AddLoRA. Default is 1.0. "
                "For identity initialization, this scales the 1s in the identity matrix. "
                "For random initialization, this scales the random values."
            )
        }
    )

class SavePeftModelCallback(transformers.TrainerCallback):
    def save_model(self, args, state, kwargs):
        logger.info('Saving PEFT checkpoint...')
        if state.best_model_checkpoint is not None:
            checkpoint_folder = os.path.join(state.best_model_checkpoint, "adapter_model")
        else:
            checkpoint_folder = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")

        peft_model_path = os.path.join(checkpoint_folder, "adapter_model")
        kwargs["model"].save_pretrained(peft_model_path)
        kwargs["tokenizer"].save_pretrained(peft_model_path)

    def on_save(self, args, state, control, **kwargs):
        self.save_model(args, state, kwargs)
        return control

    def on_train_end(self, args, state, control, **kwargs):
        def touch(fname, times=None):
            with open(fname, 'a'):
                os.utime(fname, times)
        touch(os.path.join(args.output_dir, 'completed'))
        self.save_model(args, state, kwargs)

def get_last_checkpoint(checkpoint_dir):
    if os.path.isdir(checkpoint_dir):
        is_completed = os.path.exists(os.path.join(checkpoint_dir, 'completed'))
        if is_completed: return None
        max_step = 0
        for filename in os.listdir(checkpoint_dir):
            if os.path.isdir(os.path.join(checkpoint_dir, filename)) and filename.startswith(PREFIX_CHECKPOINT_DIR):
                max_step = max(max_step, int(filename.replace(PREFIX_CHECKPOINT_DIR + '-', '')))
        if max_step == 0: return None
        latest_ckpt_dir = os.path.join(checkpoint_dir, f'{PREFIX_CHECKPOINT_DIR}-{max_step}')
        logger.info(f"Found a previous checkpoint at: {checkpoint_dir}")
        return latest_ckpt_dir
    return None

def is_t5_model(model_name_or_path):
    """检查是否是T5模型"""
    return "t5" in model_name_or_path.lower()

def build_model(script_args, checkpoint_dir, num_labels):
    if script_args.full_finetune:
        assert script_args.bits in [16, 32]
    
    compute_dtype = (torch.bfloat16 if script_args.bf16 else torch.float32)
    
    # 检查是否是T5模型
    is_t5 = is_t5_model(script_args.model_name_or_path)
    
    if is_t5:
        # T5模型使用Seq2SeqLM
        model = transformers.AutoModelForSeq2SeqLM.from_pretrained(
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
            attn_implementation=script_args.attn_implementation,
        )
    else:
        # BERT类模型使用SequenceClassification
        config = AutoConfig.from_pretrained(
            script_args.model_name_or_path,
            num_labels=num_labels,
            finetuning_task=script_args.task_name,
            trust_remote_code=True,
        )
        
        model = transformers.AutoModelForSequenceClassification.from_pretrained(
            script_args.model_name_or_path,
            config=config,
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
            attn_implementation=script_args.attn_implementation,
        )
    
    if not script_args.full_finetune:
        if script_args.bits < 16:
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=script_args.gradient_checkpointing)

        if checkpoint_dir is not None:
            logger.info(f"Loading adapters from {checkpoint_dir}.")
            model = PeftModel.from_pretrained(model, checkpoint_dir, is_trainable=True)
        elif script_args.adapter_name_or_path is not None:
            logger.info(f"Loading adapters from {script_args.adapter_name_or_path}.")
            model = PeftModel.from_pretrained(model, script_args.adapter_name_or_path, is_trainable=True)
        else:
            logger.info(f'Initializing LoRA modules...')
            # T5模型的target modules不同
            if is_t5:
                # T5使用的target modules需要调整
                target_modules = script_args.target_modules.split(',')
                # 将BERT的module名称映射到T5的名称
                t5_module_mapping = {
                    "query_proj": "q",
                    "key_proj": "k", 
                    "value_proj": "v",
                    "dense": "o",
                    "q": "q",
                    "k": "k",
                    "v": "v",
                    "o": "o",
                    "wi": "wi",
                    "wo": "wo"
                }
                target_modules = [t5_module_mapping.get(m, m) for m in target_modules]
            else:
                target_modules = script_args.target_modules.split(',')
            
            peft_config = LoraConfig(
                use_dora=script_args.use_dora,
                task_type=TaskType.SEQ_2_SEQ_LM if is_t5 else TaskType.SEQ_CLS,
                target_modules=target_modules,
                inference_mode=False,
                r=script_args.lora_rank, 
                lora_alpha=script_args.lora_alpha,
                lora_dropout=script_args.lora_dropout,
                use_additive=script_args.use_additive,
            )
            model = get_peft_model(model, peft_config)
            model.print_trainable_parameters()

    return model

def preprocess_function_for_t5(examples, tokenizer, task_name, sentence1_key, sentence2_key, max_length):
    """为T5模型预处理GLUE数据"""
    # 构建输入文本
    inputs = []
    batch_size = len(examples[sentence1_key])
    
    for i in range(batch_size):
        if sentence2_key is None:
            # 单句任务
            input_text = f"{task_name} sentence: {examples[sentence1_key][i]}"
        else:
            # 句对任务
            if task_name == "mnli":
                input_text = f"mnli premise: {examples[sentence1_key][i]} hypothesis: {examples[sentence2_key][i]}"
            elif task_name == "qnli":
                input_text = f"qnli question: {examples[sentence1_key][i]} sentence: {examples[sentence2_key][i]}"
            else:
                input_text = f"{task_name} sentence1: {examples[sentence1_key][i]} sentence2: {examples[sentence2_key][i]}"
        inputs.append(input_text)
    
    # 编码输入
    model_inputs = tokenizer(
        inputs,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_tensors=None,  # 返回list格式
    )
    
    # 构建标签
    if "label" in examples:
        # 将数字标签转换为文本标签
        labels = []
        label_mapping = T5_LABEL_TOKEN_MAPPING.get(task_name, {})
        
        for label in examples["label"]:
            if task_name == "stsb":
                # 回归任务，直接使用数值
                labels.append(str(round(label, 2)))
            else:
                # 分类任务，使用映射
                labels.append(label_mapping.get(label, str(label)))
        
        # 编码标签
        with tokenizer.as_target_tokenizer():
            labels_encoded = tokenizer(
                labels,
                max_length=10,  # 标签很短
                padding="max_length",
                truncation=True,
                return_tensors=None,  # 返回list格式
            )
        
        # 将pad token的标签设置为-100
        label_ids = []
        for label in labels_encoded["input_ids"]:
            label_ids.append([(l if l != tokenizer.pad_token_id else -100) for l in label])
        
        model_inputs["labels"] = label_ids
    
    return model_inputs

def preprocess_function(examples, tokenizer, sentence1_key, sentence2_key, padding, max_length):
    """Tokenize the texts for GLUE tasks."""
    args = (
        (examples[sentence1_key],) if sentence2_key is None 
        else (examples[sentence1_key], examples[sentence2_key])
    )
    result = tokenizer(*args, padding=padding, max_length=max_length, truncation=True)
    
    # 保留标签
    if "label" in examples:
        result["labels"] = examples["label"]
    
    return result

def compute_metrics_for_t5(eval_preds, tokenizer, task_name):
    """为T5模型计算GLUE指标"""
    predictions, labels = eval_preds
    
    # 解码预测和标签
    decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)
    
    # 处理标签中的-100
    labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
    
    # 清理预测和标签
    decoded_preds = [pred.strip() for pred in decoded_preds]
    decoded_labels = [label.strip() for label in decoded_labels]
    
    if task_name == "stsb":
        # 回归任务
        pred_scores = []
        label_scores = []
        for pred, label in zip(decoded_preds, decoded_labels):
            try:
                pred_score = float(pred)
                label_score = float(label)
                # 限制在0-5范围内
                pred_score = max(0.0, min(5.0, pred_score))
                pred_scores.append(pred_score)
                label_scores.append(label_score)
            except:
                # 如果转换失败，使用默认值
                pred_scores.append(2.5)
                label_scores.append(float(label) if label else 2.5)
        
        pearson_corr = pearsonr(pred_scores, label_scores)[0]
        spearman_corr = spearmanr(pred_scores, label_scores)[0]
        combined_score = (pearson_corr + spearman_corr) / 2
        
        return {
            "pearson": pearson_corr,
            "spearmanr": spearman_corr,
            "combined_score": combined_score
        }
    else:
        # 分类任务
        # 创建标签的反向映射
        label_mapping = T5_LABEL_TOKEN_MAPPING.get(task_name, {})
        reverse_mapping = {v: k for k, v in label_mapping.items()}
        
        pred_labels = []
        true_labels = []
        
        for pred, label in zip(decoded_preds, decoded_labels):
            # 尝试从映射中获取标签
            if pred in reverse_mapping:
                pred_label = reverse_mapping[pred]
            else:
                # 尝试将预测解析为数字
                try:
                    pred_label = int(pred)
                except:
                    pred_label = 0  # 默认标签
            
            if label in reverse_mapping:
                true_label = reverse_mapping[label]
            else:
                try:
                    true_label = int(label)
                except:
                    true_label = 0
            
            pred_labels.append(pred_label)
            true_labels.append(true_label)
        
        # 计算指标
        if task_name == "cola":
            # Matthews correlation coefficient
            mcc = matthews_corrcoef(true_labels, pred_labels)
            # 添加 accuracy 计算
            acc = accuracy_score(true_labels, pred_labels)
            result = {
                "matthews_correlation": mcc,
                "accuracy": acc  # 新增 accuracy
            }
            return result
        elif task_name in ["mrpc", "qqp"]:
            acc = accuracy_score(true_labels, pred_labels)
            f1 = f1_score(true_labels, pred_labels)
            return {"accuracy": acc, "f1": f1}
        else:
            return {"accuracy": accuracy_score(true_labels, pred_labels)}

def compute_metrics(eval_preds, is_regression, task_name):
    """Compute metrics for GLUE tasks - 与LoftQ保持一致"""
    predictions, labels = eval_preds
    
    # 处理可能的元组格式
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    
    if is_regression:
        predictions = np.squeeze(predictions)
    else:
        predictions = np.argmax(predictions, axis=1)
    
    if task_name == "cola":
        # Matthews correlation coefficient
        mcc = matthews_corrcoef(labels, predictions)
        # 添加 accuracy 计算
        acc = accuracy_score(labels, predictions)
        result = {
            "matthews_correlation": mcc,
            "accuracy": acc  # 新增 accuracy
        }
        return result
    elif task_name == "stsb":
        # Pearson and Spearman correlations
        pearson_corr = pearsonr(predictions, labels)[0]
        spearman_corr = spearmanr(predictions, labels)[0]
        # 计算combined_score作为pearson和spearman的平均值
        combined_score = (pearson_corr + spearman_corr) / 2
        return {
            "pearson": pearson_corr,
            "spearmanr": spearman_corr,
            "combined_score": combined_score  # 主要指标
        }
    elif task_name in ["mrpc", "qqp"]:
        # 重要：返回F1作为主要指标
        acc = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions)
        return {
            "accuracy": acc,
            "f1": f1  # 主要指标
        }
    else:
        # Default to accuracy for other tasks
        return {"accuracy": accuracy_score(labels, predictions)}

def train():
    parser = transformers.HfArgumentParser(TrainingArguments)
    script_args = parser.parse_args_into_dataclasses()[0]
    
    # Setup logging
    log_level = script_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()
    
    if script_args.local_rank == 0:
        logger.info('='*100)
        logger.info(script_args)
    
    # Set seed for reproducibility
    transformers.set_seed(script_args.seed)
    
    # 检查是否是T5模型
    is_t5 = is_t5_model(script_args.model_name_or_path)
    
    # Load GLUE dataset
    raw_datasets = load_dataset("glue", script_args.task_name)
    
    # Determine task type and labels
    is_regression = script_args.task_name == "stsb"
    if not is_regression:
        label_list = raw_datasets["train"].features["label"].names
        num_labels = len(label_list)
    else:
        num_labels = 1
    
    # Set metric for best model - 使用GLUE_METRICS中的配置
    if script_args.metric_for_best_model is None:
        script_args.metric_for_best_model = GLUE_METRICS[script_args.task_name]
    
    # Load tokenizer
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        script_args.model_name_or_path,
        use_fast=True,
        trust_remote_code=True,
    )
    
    # 对于T5，确保有正确的特殊token
    if is_t5:
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id
    
    # Get task specific keys
    sentence1_key, sentence2_key = TASK_TO_KEYS[script_args.task_name]
    
    # Padding strategy
    padding = "max_length" if script_args.pad_to_max_length else False
    
    # Preprocess datasets
    if is_t5:
        # T5特定的预处理
        def preprocess_wrapper(examples):
            return preprocess_function_for_t5(
                examples, tokenizer, script_args.task_name,
                sentence1_key, sentence2_key, script_args.max_seq_length
            )
        
        # 删除原始数据集中的'idx'列，避免与transformers冲突
        raw_datasets = raw_datasets.remove_columns(['idx'] if 'idx' in raw_datasets['train'].column_names else [])
        
        tokenized_datasets = raw_datasets.map(
            preprocess_wrapper,
            batched=True,
            desc="Running tokenizer on dataset",
            remove_columns=raw_datasets["train"].column_names,  # 删除原始列
        )
    else:
        # BERT类模型的预处理
        def preprocess_wrapper(examples):
            return preprocess_function(
                examples, tokenizer, sentence1_key, sentence2_key, 
                padding, script_args.max_seq_length
            )
        
        # BERT模型：只删除文本列，保留label列
        columns_to_remove = list(raw_datasets["train"].features.keys())
        columns_to_remove.remove("label")  # 保留label列
        if "idx" in columns_to_remove:
            columns_to_remove.remove("idx")  # 有些数据集可能需要idx
        
        tokenized_datasets = raw_datasets.map(
            preprocess_wrapper,
            batched=True,
            desc="Running tokenizer on dataset",
            remove_columns=columns_to_remove,  # 只删除文本列
        )
    
    # Select datasets
    train_dataset = tokenized_datasets["train"]
    eval_dataset = tokenized_datasets["validation_matched" if script_args.task_name == "mnli" else "validation"]
    
    # Also prepare mnli-mm for evaluation if task is mnli
    eval_dataset_mm = None
    if script_args.task_name == "mnli":
        eval_dataset_mm = tokenized_datasets["validation_mismatched"]
    
    # Load model
    resume_from_checkpoint_dir = get_last_checkpoint(script_args.output_dir)
    model = build_model(script_args, resume_from_checkpoint_dir, num_labels)
    
    if script_args.local_rank == 0:
        logger.info(f"Training dataset samples: {len(train_dataset)}")
        logger.info(f"Evaluation dataset samples: {len(eval_dataset)}")
        if eval_dataset_mm:
            logger.info(f"Evaluation dataset (mismatched) samples: {len(eval_dataset_mm)}")
    
    # Create compute metrics function
    if is_t5:
        compute_metrics_fn = lambda eval_preds: compute_metrics_for_t5(eval_preds, tokenizer, script_args.task_name)
    else:
        compute_metrics_fn = lambda eval_preds: compute_metrics(eval_preds, is_regression, script_args.task_name)
    
    # Data collator
    if is_t5:
        # T5需要特殊的data collator
        from transformers import DataCollatorForSeq2Seq
        data_collator = DataCollatorForSeq2Seq(
            tokenizer,
            model=model,
            label_pad_token_id=-100,
            pad_to_multiple_of=8 if script_args.fp16 else None
        )
    else:
        data_collator = transformers.DataCollatorWithPadding(
            tokenizer, 
            pad_to_multiple_of=8 if script_args.fp16 else None
        )
    
    # Initialize trainer
    if is_t5:
        # 为T5创建Seq2SeqTrainingArguments
        training_args = Seq2SeqTrainingArguments(
            output_dir=script_args.output_dir,
            overwrite_output_dir=script_args.overwrite_output_dir,
            do_train=script_args.do_train,
            do_eval=script_args.do_eval,
            evaluation_strategy=script_args.eval_strategy,
            save_strategy=script_args.save_strategy,
            per_device_train_batch_size=script_args.per_device_train_batch_size,
            per_device_eval_batch_size=script_args.per_device_eval_batch_size,
            learning_rate=script_args.learning_rate,
            num_train_epochs=script_args.num_train_epochs,
            warmup_ratio=script_args.warmup_ratio,
            weight_decay=script_args.weight_decay,
            logging_steps=script_args.logging_steps,
            save_total_limit=script_args.save_total_limit,
            load_best_model_at_end=script_args.load_best_model_at_end,
            metric_for_best_model=script_args.metric_for_best_model,
            greater_is_better=True,
            fp16=script_args.fp16,
            bf16=script_args.bf16,
            seed=script_args.seed,
            report_to=script_args.report_to,
            lr_scheduler_type=script_args.lr_scheduler_type,
            optim=script_args.optim,
            predict_with_generate=True,
            generation_max_length=10,
            generation_num_beams=1,
        )
        
        trainer = Seq2SeqTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics_fn,
            tokenizer=tokenizer,
            data_collator=data_collator,
        )
    else:
        trainer = Trainer(
            model=model,
            args=script_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            compute_metrics=compute_metrics_fn,
            tokenizer=tokenizer,
            data_collator=data_collator,
        )
    
    if not script_args.full_finetune:
        trainer.add_callback(SavePeftModelCallback)
    
    # Train
    trainer.train(resume_from_checkpoint=resume_from_checkpoint_dir)
    
    # Evaluate on validation set
    logger.info("*** Evaluate ***")
    metrics = trainer.evaluate(eval_dataset=eval_dataset)
    trainer.log_metrics("eval", metrics)
    trainer.save_metrics("eval", metrics)
    
    # Additional evaluation for MNLI mismatched
    if eval_dataset_mm is not None:
        logger.info("*** Evaluate MNLI-MM ***")
        metrics_mm = trainer.evaluate(eval_dataset=eval_dataset_mm, metric_key_prefix="eval_mm")
        trainer.log_metrics("eval_mm", metrics_mm)
    
    # Save model
    trainer.save_state()
    if not script_args.full_finetune and script_args.merge:
        model = model.merge_and_unload()
        model.save_pretrained(script_args.output_dir)
        tokenizer.save_pretrained(script_args.output_dir)
    elif script_args.full_finetune:
        trainer.save_model(script_args.output_dir)

if __name__ == "__main__":
    train()