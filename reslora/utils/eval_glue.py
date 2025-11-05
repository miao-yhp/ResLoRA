#!/usr/bin/env python
# coding=utf-8

"""
GLUE评估结果处理脚本
读取训练输出的metrics文件并格式化显示结果
"""

import json
import os
import argparse
from pathlib import Path

# GLUE任务的主要评估指标
TASK_TO_METRIC = {
    "cola": "matthews_correlation",
    "sst2": "accuracy", 
    "mrpc": "f1",
    "stsb": "pearson",
    "qqp": "f1",
    "mnli": "accuracy",
    "qnli": "accuracy",
    "rte": "accuracy",
    "wnli": "accuracy"
}

# 所有GLUE任务
GLUE_TASKS = ["cola", "sst2", "mrpc", "stsb", "qqp", "mnli", "qnli", "rte", "wnli"]

def read_metrics(output_dir, task_name):
    """读取评估指标"""
    metrics = {}
    
    # 读取eval_results.json
    eval_file = os.path.join(output_dir, "eval_results.json")
    if os.path.exists(eval_file):
        with open(eval_file, 'r') as f:
            eval_metrics = json.load(f)
            metrics.update(eval_metrics)
    
    # 读取all_results.json
    all_results_file = os.path.join(output_dir, "all_results.json")
    if os.path.exists(all_results_file):
        with open(all_results_file, 'r') as f:
            all_metrics = json.load(f)
            metrics.update(all_metrics)
    
    # 对于MNLI，还要读取mismatched结果
    if task_name == "mnli":
        eval_mm_file = os.path.join(output_dir, "eval_mismatched_results.json")
        if os.path.exists(eval_mm_file):
            with open(eval_mm_file, 'r') as f:
                mm_metrics = json.load(f)
                # 重命名键以区分matched和mismatched
                for key, value in mm_metrics.items():
                    if not key.endswith("_mismatched"):
                        metrics[f"{key}_mismatched"] = value
    
    return metrics

def format_metric_value(value):
    """格式化指标值"""
    if isinstance(value, float):
        # 百分比形式显示
        if value <= 1.0:
            return f"{value * 100:.2f}%"
        else:
            return f"{value:.4f}"
    return str(value)

def print_results(task_name, metrics):
    """打印格式化的结果"""
    print(f"\n{'='*60}")
    print(f"GLUE Task: {task_name.upper()}")
    print(f"{'='*60}")
    
    # 获取主要指标
    main_metric = TASK_TO_METRIC.get(task_name, "accuracy")
    
    # 打印主要指标
    if f"eval_{main_metric}" in metrics:
        value = metrics[f"eval_{main_metric}"]
        print(f"\nMain Metric ({main_metric}): {format_metric_value(value)}")
    
    # 打印所有评估指标
    print(f"\n{'All Evaluation Metrics':^60}")
    print(f"{'-'*60}")
    
    eval_metrics = {k: v for k, v in metrics.items() if k.startswith("eval_")}
    for key in sorted(eval_metrics.keys()):
        metric_name = key.replace("eval_", "")
        value = eval_metrics[key]
        print(f"{metric_name:30s} {format_metric_value(value):>20s}")
    
    # 打印训练指标
    if any(k.startswith("train_") for k in metrics):
        print(f"\n{'Training Metrics':^60}")
        print(f"{'-'*60}")
        
        train_metrics = {k: v for k, v in metrics.items() if k.startswith("train_")}
        for key in sorted(train_metrics.keys()):
            metric_name = key.replace("train_", "")
            value = train_metrics[key]
            if isinstance(value, (int, float)):
                print(f"{metric_name:30s} {value:>20.4f}")
            else:
                print(f"{metric_name:30s} {str(value):>20s}")
    
    print(f"\n{'='*60}\n")

def print_summary_table(results_dict):
    """打印所有任务的汇总表"""
    print(f"\n{'GLUE Evaluation Summary':^80}")
    print(f"{'='*80}")
    print(f"{'Task':<10} {'Metric':<25} {'Value':<20} {'Status':<15}")
    print(f"{'-'*80}")
    
    for task in GLUE_TASKS:
        if task in results_dict:
            metrics = results_dict[task]
            main_metric = TASK_TO_METRIC.get(task, "accuracy")
            metric_key = f"eval_{main_metric}"
            
            if metric_key in metrics:
                value = metrics[metric_key]
                formatted_value = format_metric_value(value)
                status = "✓ Completed"
            else:
                formatted_value = "N/A"
                status = "✗ Missing"
            
            print(f"{task.upper():<10} {main_metric:<25} {formatted_value:<20} {status:<15}")
            
            # 对于MNLI，还要显示mismatched结果
            if task == "mnli" and f"eval_{main_metric}_mismatched" in metrics:
                value_mm = metrics[f"eval_{main_metric}_mismatched"]
                formatted_value_mm = format_metric_value(value_mm)
                print(f"{'MNLI-MM':<10} {main_metric + ' (mismatched)':<25} {formatted_value_mm:<20} {'✓ Completed':<15}")
    
    print(f"{'='*80}\n")

def save_summary(results_dict, output_file):
    """保存汇总结果到文件"""
    summary = {}
    
    for task in GLUE_TASKS:
        if task in results_dict:
            metrics = results_dict[task]
            main_metric = TASK_TO_METRIC.get(task, "accuracy")
            metric_key = f"eval_{main_metric}"
            
            task_summary = {
                "main_metric": main_metric,
                "value": metrics.get(metric_key, None)
            }
            
            # 添加所有评估指标
            task_summary["all_metrics"] = {
                k.replace("eval_", ""): v 
                for k, v in metrics.items() 
                if k.startswith("eval_")
            }
            
            summary[task] = task_summary
    
    with open(output_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Summary saved to: {output_file}")

def main():
    parser = argparse.ArgumentParser(description="Evaluate GLUE results")
    parser.add_argument("--task_name", type=str, default=None, 
                        help="Specific GLUE task name. If not provided, evaluate all tasks.")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Directory containing the model outputs")
    parser.add_argument("--summary_file", type=str, default=None,
                        help="File to save the summary results")
    
    args = parser.parse_args()
    
    # 确定要评估的任务
    if args.task_name:
        tasks_to_eval = [args.task_name.lower()]
    else:
        # 尝试从输出目录推断任务
        output_path = Path(args.output_dir)
        task_found = False
        for task in GLUE_TASKS:
            if task in output_path.name.lower():
                tasks_to_eval = [task]
                task_found = True
                print(f"Detected task: {task}")
                break
        
        if not task_found:
            # 评估所有任务
            print("Evaluating all GLUE tasks...")
            tasks_to_eval = GLUE_TASKS
    
    # 收集结果
    all_results = {}
    
    for task in tasks_to_eval:
        # 构建任务特定的输出目录
        if args.task_name or len(tasks_to_eval) == 1:
            task_output_dir = args.output_dir
        else:
            task_output_dir = os.path.join(args.output_dir, f"glue-{task}-LoRA-Llama-2-7b")
        
        if os.path.exists(task_output_dir):
            metrics = read_metrics(task_output_dir, task)
            if metrics:
                all_results[task] = metrics
                print_results(task, metrics)
            else:
                print(f"Warning: No metrics found for task {task} in {task_output_dir}")
        else:
            print(f"Warning: Output directory not found for task {task}: {task_output_dir}")
    
    # 打印汇总表
    if len(all_results) > 1:
        print_summary_table(all_results)
    
    # 保存汇总结果
    if args.summary_file:
        save_summary(all_results, args.summary_file)
    elif len(all_results) > 1:
        summary_file = os.path.join(args.output_dir, "glue_summary.json")
        save_summary(all_results, summary_file)

if __name__ == "__main__":
    main()