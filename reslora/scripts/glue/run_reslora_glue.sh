#!/bin/bash

#SBATCH --job-name=glue_reslora-v3-random
#SBATCH --partition=gpu-a30
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --gres=gpu:4
#SBATCH --output=%j.out
#SBATCH --error=%j.err

# Configure Hugging Face mirror
export HF_ENDPOINT=https://hf-mirror.com

# GLUE task hyperparameters based on PiSSA paper Table 7 (DeBERTa-v3-base)
declare -A epochs=(["mnli"]=5 ["mrpc"]=20 ["qnli"]=10 ["qqp"]=10 ["rte"]=50 ["sst2"]=20 ["stsb"]=20 ["cola"]=20)
declare -A bs=(["mnli"]=16 ["mrpc"]=32 ["qnli"]=32 ["qqp"]=16 ["rte"]=16 ["sst2"]=16 ["stsb"]=8 ["cola"]=16)
declare -A lr=(["mnli"]="3e-5" ["mrpc"]="1e-4" ["qnli"]="3e-5" ["qqp"]="3e-5" ["rte"]="3e-5" ["sst2"]="3e-5" ["stsb"]="3e-5" ["cola"]="3e-5")
declare -A lora_alpha=(["mnli"]=8 ["mrpc"]=8 ["qnli"]=8 ["qqp"]=8 ["rte"]=8 ["sst2"]=8 ["stsb"]=8 ["cola"]=8)


declare -A metrics=(["mnli"]="accuracy" ["mrpc"]="f1" ["qnli"]="accuracy" ["qqp"]="f1" ["rte"]="accuracy" ["sst2"]="accuracy" ["stsb"]="combined_score" ["cola"]="matthews_correlation")

# 
declare -A max_len=(["mnli"]=512 ["mrpc"]=128 ["qnli"]=512 ["qqp"]=512 ["rte"]=512 ["sst2"]=128 ["stsb"]=128 ["cola"]=128)

# Base model - 
BASE_MODEL="/home/xmg1006/model/deberta_v3_base"
#BASE_MODEL="/home/xmg1006/model/Roberta-large"
# 或使用HuggingFace模型
# BASE_MODEL="microsoft/deberta-v3-base"

# Function to run single task
run_task() {
    local task_name=$1
    local learning_rate=${lr[$task_name]}
    local num_train_epochs=${epochs[$task_name]}
    local per_device_train_batch_size=${bs[$task_name]}
    local max_seq_length=${max_len[$task_name]}
    local metric=${metrics[$task_name]}
    local lora_alpha_value=${lora_alpha[$task_name]}
    
    # LoRA parameters based on PiSSA paper
    local lora_rank=8
    local lora_dropout=0.0 
    
    # DeBERTa-v3的target modules
    local target_modules="query_proj,key_proj,value_proj,dense"
    local output_dir="output/glue/deberta-v3-base-reslora-${task_name}-r${lora_rank}"
    echo "Running ${task_name} with:"
    echo "  lr=${learning_rate}"
    echo "  epochs=${num_train_epochs}"
    echo "  batch_size=${per_device_train_batch_size}"
    echo "  max_seq_length=${max_seq_length}"
    echo "  metric=${metric}"
    echo "  lora_alpha=${lora_alpha_value}"
    
    python train_glue.py \
        --model_name_or_path $BASE_MODEL \
        --task_name $task_name \
        --use_additive True \
        --additive_mode BI+IA \
        --i_init_mode random \
        --i_scale 1 \
        --do_train \
        --do_eval \
        --max_seq_length $max_seq_length \
        --per_device_train_batch_size $per_device_train_batch_size \
        --per_device_eval_batch_size $per_device_train_batch_size \
        --learning_rate $learning_rate \
        --num_train_epochs $num_train_epochs \
        --output_dir $output_dir \
        --overwrite_output_dir \
        --save_strategy epoch \
        --eval_strategy epoch \
        --load_best_model_at_end True \
        --metric_for_best_model $metric \
        --warmup_ratio 0.06 \
        --weight_decay 0.0 \
        --logging_steps 50 \
        --save_total_limit 2 \
        --full_finetune False \
        --lora_rank $lora_rank \
        --lora_alpha $lora_alpha_value \
        --lora_dropout $lora_dropout \
        --target_modules $target_modules \
        --pad_to_max_length True \
        --lr_scheduler_type "linear" \
        --gradient_accumulation_steps 1 \
        --report_to tensorboard
}

# Run all GLUE tasks
#tasks=("cola" "sst2" "mrpc" "qqp" "stsb" "mnli" "qnli" "rte")
tasks=("mrpc" "qqp" "stsb" "mnli" "qnli" "rte")
# 也可以只运行单个任务进行测试
# tasks=("mrpc")

for task in "${tasks[@]}"; do
    echo "="*80
    echo "Starting task: $task"
    echo "="*80
    run_task $task
    echo "Task $task completed!"
    echo ""
done

echo "All GLUE tasks completed!"
echo "Results saved in: output/glue/"