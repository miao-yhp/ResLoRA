#!/usr/bin/env python3
"""Controlled DeBERTa-v3 GLUE runner for the TPAMI revision."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from peft.utils.save_and_load import set_peft_model_state_dict
from safetensors.torch import load_file as load_safetensors
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer, Trainer
from transformers.trainer_utils import get_last_checkpoint

if os.environ.get("RESLORA_DISABLE_DEEPSPEED_IMPORT") == "1":
    # Agentflow has the PyTorch CUDA runtime but no toolkit for the installed,
    # unused DeepSpeed package. Avoid importing it in ordinary single-GPU runs.
    import accelerate.utils.other as accelerate_other

    accelerate_other.is_deepspeed_available = lambda: False


TASKS: dict[str, dict[str, Any]] = {
    "cola": {
        "keys": ("sentence", None),
        "epochs": 20,
        "batch": 16,
        "lr": 3e-5,
        "max_length": 128,
        "metric": "matthews_correlation",
    },
    "sst2": {
        "keys": ("sentence", None),
        "epochs": 20,
        "batch": 16,
        "lr": 3e-5,
        "max_length": 128,
        "metric": "accuracy",
    },
    "mrpc": {
        "keys": ("sentence1", "sentence2"),
        "epochs": 20,
        "batch": 32,
        "lr": 1e-4,
        "max_length": 128,
        "metric": "f1",
    },
    "qnli": {
        "keys": ("question", "sentence"),
        "epochs": 10,
        "batch": 32,
        "lr": 3e-5,
        "max_length": 512,
        "metric": "accuracy",
    },
    "mnli": {
        "keys": ("premise", "hypothesis"),
        "epochs": 5,
        "batch": 16,
        "lr": 3e-5,
        "max_length": 512,
        "metric": "accuracy",
    },
}

METHODS: dict[str, dict[str, Any]] = {
    "lora_standard": {"use_reslora": False, "init_lora_weights": True},
    "reslora_full": {
        "use_reslora": True,
        "reslora_mode": "BI+IA",
        "init_lora_weights": True,
    },
    # Match the existing GLUE BI+IA cohort (reslora_full). These controls use
    # the same standard LoRA initialization and differ only in the active path.
    "reslora_bi_standard": {
        "use_reslora": True,
        "reslora_mode": "BI",
        "init_lora_weights": True,
    },
    "reslora_ia_standard": {
        "use_reslora": True,
        "reslora_mode": "IA",
        "init_lora_weights": True,
    },
    "reslora_zero": {
        "use_reslora": True,
        "reslora_mode": "BI+IA",
        "init_lora_weights": "reslora_zero",
    },
    "reslora_bi_zero": {
        "use_reslora": True,
        "reslora_mode": "BI",
        "init_lora_weights": "reslora_zero",
    },
    "reslora_ia_zero": {
        "use_reslora": True,
        "reslora_mode": "IA",
        "init_lora_weights": "reslora_zero",
    },
    # Match the symmetric branch-ablation initialization used for Code/Math.
    # These are ordinary three-seed runs, not separate initialization controls.
    "reslora_bi_both_nonzero": {
        "use_reslora": True,
        "reslora_mode": "BI",
        "init_lora_weights": "reslora_both_nonzero",
        "factor_init_scale": 0.1,
    },
    "reslora_ia_both_nonzero": {
        "use_reslora": True,
        "reslora_mode": "IA",
        "init_lora_weights": "reslora_both_nonzero",
        "factor_init_scale": 0.1,
    },
    "reslora_both_nonzero": {
        "use_reslora": True,
        "reslora_mode": "BI+IA",
        "init_lora_weights": "reslora_both_nonzero",
        "factor_init_scale": 0.1,
    },
}

TARGET_MODULES = ["query_proj", "key_proj", "value_proj", "dense"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--alpha", type=float, default=8.0)
    parser.add_argument("--projection_init", default="identity")
    parser.add_argument("--projection_scale", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--max_train_samples", type=int)
    parser.add_argument("--max_eval_samples", type=int)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def method_config(args: argparse.Namespace) -> dict[str, Any]:
    config = dict(METHODS[args.method])
    config.update(
        {
            "r": args.rank,
            "lora_alpha": args.alpha,
            "lora_dropout": 0.0,
            "target_modules": TARGET_MODULES,
            "projection_init": args.projection_init,
            "projection_scale": args.projection_scale,
        }
    )
    return config


def load_best_adapter(
    model: Any,
    checkpoint: str | os.PathLike[str],
    run_dir: str | os.PathLike[str] | None = None,
) -> Path:
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.is_dir() and run_dir is not None:
        mounted_path = Path(run_dir) / checkpoint_path.name
        if mounted_path.is_dir():
            checkpoint_path = mounted_path
    safe_path = checkpoint_path / "adapter_model.safetensors"
    binary_path = checkpoint_path / "adapter_model.bin"
    if safe_path.is_file():
        state_dict = load_safetensors(str(safe_path), device="cpu")
        source_path = safe_path
    elif binary_path.is_file():
        state_dict = torch.load(binary_path, map_location="cpu", weights_only=True)
        source_path = binary_path
    else:
        raise FileNotFoundError(f"Missing adapter weights in {checkpoint_path}")

    adapters = list(getattr(model, "active_adapters", []))
    if len(adapters) != 1:
        raise ValueError(f"Expected one active adapter, found {adapters}")
    load_result = set_peft_model_state_dict(model, state_dict, adapter_name=adapters[0])
    unexpected = list(getattr(load_result, "unexpected_keys", []))
    if unexpected:
        raise ValueError(f"Unexpected adapter keys in {source_path}: {unexpected}")
    # The PEFT loader legitimately reports the frozen base-model parameters as
    # missing because checkpoints contain adapter weights only.  Restrict the
    # integrity check to adapter-owned keys so a truncated adapter cannot pass
    # silently while the expected base-model omissions remain harmless.
    adapter_token = f".{adapters[0]}."
    missing = list(getattr(load_result, "missing_keys", []))
    missing_adapter = [
        key
        for key in missing
        if (".lora_A" in key or ".lora_B" in key or ".modules_to_save" in key)
        and adapter_token in key
    ]
    if missing_adapter:
        raise ValueError(f"Missing adapter keys in {source_path}: {missing_adapter}")
    return source_path


def compute_metrics(task: str, prediction: transformers.EvalPrediction) -> dict[str, float]:
    logits = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
    labels = prediction.label_ids
    if task == "stsb":
        values = np.squeeze(logits)
        return {
            "pearson": float(pearsonr(values, labels)[0]),
            "spearmanr": float(spearmanr(values, labels)[0]),
        }

    values = np.argmax(logits, axis=-1)
    if task == "cola":
        return {
            "matthews_correlation": float(matthews_corrcoef(labels, values)),
            "accuracy": float(accuracy_score(labels, values)),
        }
    if task == "mrpc":
        return {
            "f1": float(f1_score(labels, values)),
            "accuracy": float(accuracy_score(labels, values)),
        }
    return {"accuracy": float(accuracy_score(labels, values))}


def main() -> None:
    args = parse_args()
    task = TASKS[args.task]
    output_dir = Path(args.output_dir)
    completed = output_dir / "completed"
    manifest = {
        "protocol": "glue_revision_v1",
        "model_name_or_path": args.model_name_or_path,
        "task": args.task,
        "method": args.method,
        "seed": args.seed,
        "rank": args.rank,
        "alpha": args.alpha,
        "projection_scale": args.projection_scale,
        "target_modules": TARGET_MODULES,
        "task_config": task,
        "method_config": method_config(args),
        "precision": "fp32",
        "max_steps": args.max_steps,
        "max_train_samples": args.max_train_samples,
        "max_eval_samples": args.max_eval_samples,
        "best_model_loading": "manual_peft_state_dict",
    }
    if args.dry_run:
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return

    if completed.exists():
        print(f"SKIP completed run: {output_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(output_dir / "revision_config.json", manifest)
    transformers.set_seed(args.seed)

    raw = load_dataset("glue", args.task)
    sentence1, sentence2 = task["keys"]
    label_feature = raw["train"].features["label"]
    num_labels = 1 if args.task == "stsb" else len(label_feature.names)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True)

    def tokenize(batch: dict[str, list[Any]]) -> dict[str, Any]:
        text = (batch[sentence1],) if sentence2 is None else (batch[sentence1], batch[sentence2])
        encoded = tokenizer(
            *text,
            padding="max_length",
            truncation=True,
            max_length=task["max_length"],
        )
        encoded["labels"] = batch["label"]
        return encoded

    tokenized = raw.map(
        tokenize,
        batched=True,
        remove_columns=raw["train"].column_names,
        desc=f"Tokenizing GLUE/{args.task}",
    )
    train_dataset = tokenized["train"]
    validation_name = "validation_matched" if args.task == "mnli" else "validation"
    eval_dataset = tokenized[validation_name]
    eval_mm_dataset = tokenized.get("validation_mismatched") if args.task == "mnli" else None
    if args.max_train_samples is not None:
        train_dataset = train_dataset.select(range(min(args.max_train_samples, len(train_dataset))))
    if args.max_eval_samples is not None:
        eval_dataset = eval_dataset.select(range(min(args.max_eval_samples, len(eval_dataset))))
        if eval_mm_dataset is not None:
            eval_mm_dataset = eval_mm_dataset.select(range(min(args.max_eval_samples, len(eval_mm_dataset))))

    model_config = AutoConfig.from_pretrained(
        args.model_name_or_path,
        num_labels=num_labels,
        finetuning_task=args.task,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name_or_path,
        config=model_config,
        torch_dtype=torch.float32,
    )
    peft_kwargs = method_config(args)
    peft_config = LoraConfig(task_type=TaskType.SEQ_CLS, inference_mode=False, **peft_kwargs)
    model = get_peft_model(model, peft_config)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    manifest["trainable_parameters"] = trainable
    write_json_atomic(output_dir / "revision_config.json", manifest)
    model.print_trainable_parameters()

    smoke = args.max_steps > 0
    training_args = transformers.TrainingArguments(
        output_dir=str(output_dir),
        overwrite_output_dir=True,
        do_train=True,
        do_eval=True,
        eval_strategy="no" if smoke else "epoch",
        save_strategy="no" if smoke else "epoch",
        # Transformers 4.45 calls the PEFT active_adapters list as a function.
        # Keep checkpoint selection, then load the recorded best adapter below.
        load_best_model_at_end=False,
        metric_for_best_model=task["metric"],
        greater_is_better=True,
        per_device_train_batch_size=task["batch"],
        per_device_eval_batch_size=task["batch"],
        learning_rate=task["lr"],
        num_train_epochs=task["epochs"],
        max_steps=args.max_steps,
        warmup_ratio=0.06,
        weight_decay=0.0,
        lr_scheduler_type="linear",
        logging_steps=1 if smoke else 50,
        save_total_limit=2,
        seed=args.seed,
        data_seed=args.seed,
        fp16=False,
        bf16=False,
        report_to=[],
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=transformers.DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda prediction: compute_metrics(args.task, prediction),
    )

    checkpoint = get_last_checkpoint(str(output_dir))
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    best_checkpoint = None
    best_adapter_source = None
    if not smoke:
        best_checkpoint = trainer.state.best_model_checkpoint
        if not best_checkpoint:
            raise ValueError("Formal run did not record a best model checkpoint")
        best_adapter_source = load_best_adapter(model, best_checkpoint, output_dir)
    trainer.save_metrics("train", train_result.metrics)
    metrics = trainer.evaluate(eval_dataset=eval_dataset)
    trainer.save_metrics("eval", metrics)
    if eval_mm_dataset is not None:
        metrics_mm = trainer.evaluate(eval_dataset=eval_mm_dataset, metric_key_prefix="eval_mm")
        trainer.save_metrics("eval_mm", metrics_mm)
    else:
        metrics_mm = None
    trainer.save_state()
    final_adapter = output_dir / "final_adapter"
    model.save_pretrained(final_adapter)
    tokenizer.save_pretrained(final_adapter)

    metric_key = f"eval_{task['metric']}"
    summary = {
        "formal_complete": not smoke,
        "smoke_complete": smoke,
        "task": args.task,
        "method": args.method,
        "seed": args.seed,
        "main_metric": task["metric"],
        "main_value": metrics.get(metric_key),
        "eval_metrics": metrics,
        "eval_mismatched_metrics": metrics_mm,
        "trainable_parameters": trainable,
        "best_model_checkpoint": best_checkpoint,
        "best_adapter_source": str(best_adapter_source) if best_adapter_source else None,
    }
    write_json_atomic(output_dir / "summary.json", summary)
    completed.touch()


if __name__ == "__main__":
    main()
