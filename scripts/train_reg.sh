#!/usr/bin/env bash

set -e

# size=25
clip_len=100
stride=60
# alpha_mse=1.0
# beta_siou=0.0

data_path="SportsJumpMotion/" # Joints data root dir
gt_data_root="data" # GT annotations json file root dir
dataset=sports_jump #_sz0.1 #_loao_corr
events_dir="${gt_data_root}/${dataset}"

model_name="limbkpts_cl${clip_len}_str${stride}_seed26"
output_dir="ckpt/reg/$model_name"
device="cuda:0"

export PYTHONPATH=$PYTHONPATH:.

python -u scripts/train_reg.py --dataset_root "$data_path" \
       --output_dir "$output_dir" --clip_len $clip_len --stride $stride --focal_gamma 2.0 --focal_alpha 0.25\
       --max_epochs 80 --batch_size 16 --device $device --max_jitter 20 \
       --weight_decay 5e-3 --dropout 0.4 --lr 1e-4 --warmup_epochs 10 --num_workers 8 \
       --mAP_val --events_dir $events_dir --input_joints_type "coco" --val_interval 3 --start_val_epoch 0 \
       --resnet_depth 50  --shared_head_gru --seed 26 --with_limb --with_kp \
       # --mse_alpha $alpha_mse --soft_tiou_beta $beta_siou

# Test 
test_stride=50
model_path="$output_dir/reg_model_best.pth"
results_fp="results/reg/teststr_best_${test_stride}_$model_name.json"
split="test"

echo "Model name : $model_name"

python -u scripts/test_reg.py --dataset_root $data_path --events_dir $events_dir \
       --model_path $model_path --clip_len $clip_len --tta \
       --stride $test_stride --batch_size 16 --device $device \
       --results_fp $results_fp --input_joints_type "coco" --shared_head_gru --with_limb --with_kp

python map_eval/eval.py --pred_file $results_fp --gt_data_root $gt_data_root \
               --split $split --dataset $dataset --threshold 0.35
