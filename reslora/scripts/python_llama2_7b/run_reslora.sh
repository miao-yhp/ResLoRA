#!/bin/bash
#SBATCH --job-name=reslora--python-mirsa-ia
#SBATCH --partition=gpu-a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --output=%j.out
#SBATCH --error=%j.err

export HF_ENDPOINT=https://hf-mirror.com
#BASE_MODEL="/home/xmg1006/model/7b-chat"
#BASE_MODEL="/home/xmg1006/share/qwen1.5/model"
BASE_MODEL=/home/xmg1006/model/mirsa-7b-0.1
#BASE_MODEL="/home/xmg1006/model/LLM-Research/Meta-Llama-3___1-8B-Instruct"
DATA_PATH="/home/xmg1006/model/data/pissa"

# AddLoRA 相关设置
USE_ADDITIVE=True  # 设置为 True 启用 AddLoRA，False 使用标准 LoRA
LORA_RANK=8
LORA_ALPHA=8

# 根据是否使用 AddLoRA 调整输出路径
if [ "$USE_ADDITIVE" = "True" ]; then
    OUTPUT_PATH="output/python-mirsa-r${LORA_RANK}-ia1"
    echo "Using AddLoRA (Additive decomposition) with rank=${LORA_RANK}"
else
    OUTPUT_PATH="output/python-LoRA-lama3-r${LORA_RANK}"
    echo "Using standard LoRA (Multiplicative decomposition) with rank=${LORA_RANK}"
fi

echo "Output path: $OUTPUT_PATH"

# batch size = per_device_train_batch_size * gradient_accumulation_steps * num_gpus = 128
deepspeed --master_port=16934  train.py \
    --deepspeed configs/ds_config_zero2_no_offload.json \
    --model_name_or_path $BASE_MODEL \
    --full_finetune False \
    --additive_mode IA \
    --i_init_mode identity \
    --i_scale 0.1 \
    --bf16 \
    --init_weights True \
    --use_additive $USE_ADDITIVE \
    --target_modules "q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj" \
    --lora_rank $LORA_RANK \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout 0 \
    --data_path $DATA_PATH \
    --sub_task python \
    --dataset_split train \
    --dataset_field instruction output \
    --output_dir $OUTPUT_PATH \
    --num_train_epochs 1 \
    --model_max_length 512 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 1 \
    --learning_rate 2e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --logging_steps 1 \
    --lr_scheduler_type "cosine" \
    --report_to "tensorboard" \
    --merge True \

echo "Training completed. Running evaluation..."

python utils/gen_vllm.py --model $OUTPUT_PATH --data_path $DATA_PATH --sub_task python --output_file $OUTPUT_PATH/python_response.jsonl
python utils/code_process.py --path $OUTPUT_PATH/python_response.jsonl
evalplus.evaluate --dataset humaneval --samples $OUTPUT_PATH/humaneval.jsonl
evalplus.evaluate --dataset mbpp --samples $OUTPUT_PATH/mbpp.jsonl

echo "Evaluation completed. Results saved to $OUTPUT_PATH/"