#!/bin/bash
#SBATCH --job-name=dora-python
#SBATCH --partition=gpu-a40
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=20
#SBATCH --gres=gpu:1
#SBATCH --output=%j.out
#SBATCH --error=%j.err

export HF_ENDPOINT=https://hf-mirror.com
BASE_MODEL="/home/xmg1006/model/7b-chat"
DATA_PATH="/home/xmg1006/model/data/pissa"

# DoRA 设置
LORA_RANK=8
LORA_ALPHA=8
OUTPUT_PATH="output/python-DoRA-r${LORA_RANK}"

echo "Using DoRA with rank=${LORA_RANK}, alpha=${LORA_ALPHA}"
echo "Output path: $OUTPUT_PATH"

deepspeed --master_port=16673 train.py \
    --deepspeed configs/ds_config_zero2_no_offload.json \
    --model_name_or_path $BASE_MODEL \
    --full_finetune False \
    --use_dora True \
    --bf16 \
    --init_weights True \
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
    --learning_rate 2e-4 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --logging_steps 1 \
    --lr_scheduler_type "cosine" \
    --report_to "tensorboard" \
    --merge True

echo "Training completed. Running evaluation..."

python utils/gen_vllm.py --model $OUTPUT_PATH --data_path $DATA_PATH --sub_task python --output_file $OUTPUT_PATH/python_response.jsonl
python utils/code_process.py --path $OUTPUT_PATH/python_response.jsonl
evalplus.evaluate --dataset humaneval --samples $OUTPUT_PATH/humaneval.jsonl
evalplus.evaluate --dataset mbpp --samples $OUTPUT_PATH/mbpp.jsonl

echo "Evaluation completed. Results saved to $OUTPUT_PATH/"