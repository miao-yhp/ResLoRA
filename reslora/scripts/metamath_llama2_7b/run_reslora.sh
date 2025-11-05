
BASE_MODEL="/home/xmg1006/model/7b-chat"
#BASE_MODEL="/home/share/yh114/Llama-2-13b/Llama-2-13b-hf"
#BASE_MODEL="/home/xmg1006/share/qwen1.5/model"
#BASE_MODEL="/home/xmg1006/model/mirsa-7b-0.1"
#BASE_MODEL="/home/xmg1006/model/Llama-3-8B"
#BASE_MODEL="/home/xmg1006/model/gemma-7B"
DATA_PATH="/home/xmg1006/model/data/pissa"

USE_ADDITIVE=True  
LORA_RANK=8
LORA_ALPHA=8

if [ "$USE_ADDITIVE" = "True" ]; then
    OUTPUT_PATH="output/metamath-llama3-1"
    echo "Using AddLoRA (qwen) with rank=${LORA_RANK}-BI"
else
    OUTPUT_PATH="output/metamath-LoRA-llama3-r${LORA_RANK}-ks"
    echo "Using standard LoRA (Multiplicative decomposition) with rank=${LORA_RANK}"
fi

echo "Output path: $OUTPUT_PATH"
#"ones" "orthogonal"
# batch size = per_device_train_batch_size * gradient_accumulation_steps * num_gpus = 128
deepspeed --master_port=14237 train.py \
    --deepspeed configs/ds_config_zero2_no_offload.json \
    --model_name_or_path $BASE_MODEL \
    --full_finetune False \
    --additive_mode BI+IA \
    --i_init_mode random_kaiming_normal \
    --i_scale 0.1 \
    --bf16 \
    --init_weights True \
    --use_additive $USE_ADDITIVE \
    --target_modules "q_proj,v_proj,k_proj,o_proj,gate_proj,down_proj,up_proj" \
    --lora_rank $LORA_RANK \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout 0 \
    --data_path $DATA_PATH \
    --sub_task metamath:100000 \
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
    --merge True 

echo "Training completed. Running evaluation..."

python utils/gen_vllm.py --model $OUTPUT_PATH --data_path $DATA_PATH --sub_task metamath --output_file $OUTPUT_PATH/metamath_response.jsonl
python utils/test_acc.py --input_file $OUTPUT_PATH/metamath_response.jsonl

