#!/bin/bash

#SBATCH --job-name=glue_reslora_t5base-random
#SBATCH --partition=gpu-a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --output=%j.out
#SBATCH --error=%j.err

export HF_ENDPOINT=https://hf-mirror.com

# T5-Base模型
BASE_MODEL="/home/xmg1006/model/t5-base"

# LoRA-GA论文的5个任务
#tasks=("mnli" "sst2" "cola" "qnli" "mrpc")
tasks=("mnli" "sst2" "cola" "qnli" "mrpc")
# 评估指标
declare -A metrics=(["mnli"]="accuracy" ["mrpc"]="f1" ["qnli"]="accuracy" ["sst2"]="accuracy" ["cola"]="accuracy")

# Function to run single task
run_task() {
    local task_name=$1
    local metric=${metrics[$task_name]}
    local output_dir="output/glue/t5-base-reslora-${task_name}-r8"
    
    python glue_t5.py \
        --model_name_or_path $BASE_MODEL \
        --task_name $task_name \
        --use_additive True \
        --additive_mode BI+IA \
        --i_init_mode random \
        --i_scale 1 \
        --do_train \
        --do_eval \
        --max_seq_length 128 \
        --per_device_train_batch_size 32 \
        --per_device_eval_batch_size 32 \
        --learning_rate 1e-4 \
        --num_train_epochs 1 \
        --output_dir $output_dir \
        --overwrite_output_dir \
        --save_strategy epoch \
        --eval_strategy epoch \
        --load_best_model_at_end True \
        --metric_for_best_model $metric \
        --warmup_ratio 0.03 \
        --weight_decay 0.0 \
        --logging_steps 50 \
        --save_total_limit 2 \
        --full_finetune False \
        --lora_rank 8 \
        --lora_alpha 16 \
        --lora_dropout 0.0 \
        --target_modules q,k,v,o,wi,wo \
        --pad_to_max_length True \
        --lr_scheduler_type "cosine" \
        --adam_beta1 0.9 \
        --adam_beta2 0.999 \
        --adam_epsilon 1e-8 \
        --report_to tensorboard
}

# 运行所有任务
for task in "${tasks[@]}"; do
    echo "Starting task: $task"
    run_task $task
    echo "Task $task completed!"
done

echo "All tasks completed!"