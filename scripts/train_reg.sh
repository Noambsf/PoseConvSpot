#!/usr/bin/env bash

set -e

# size=25
clip_len=100
stride=60
# alpha_mse=1.0
# beta_siou=0.0

# size=0.1
data_path="/mnt/ssd1/noam/SportsJumpMotion/"
gt_data_root="data/"
events_dir="${gt_data_root}/sports_jump" #_sz${size}"

model_name="seed26_focal2p0_limbkpts_cl${clip_len}_str${stride}"

output_dir="output/reg/$model_name"
device="cuda:0"

export PYTHONPATH=$PYTHONPATH:.

python -u scripts/train_reg.py --dataset_root "$data_path" \
       --output_dir "$output_dir" --clip_len $clip_len --stride $stride --focal_loss --focal_gamma 2.0 \
       --max_epochs 80 --batch_size 16 --device $device --max_jitter 20 \
       --weight_decay 5e-3 --dropout 0.4 --lr 1e-4 --warmup_epochs 10 --num_workers 8 \
       --mAP_val --events_dir $events_dir --input_joints_type "coco" --val_interval 3 --start_val_epoch 0 \
       --resnet_depth 50  --shared_head_gru --seed 26 --with_limb --with_kp \
       # --mse_alpha $alpha_mse --soft_tiou_beta $beta_siou

# # Test 
# test_stride=50
# model_path="$output_dir/reg_model_last.pth"
# results_fp="results/reg/teststr_last_${test_stride}_$model_name.json"
# split="test"

# echo "Model name : $model_name"

# python -u scripts/test_reg.py --dataset_root $data_path --events_dir $events_dir --ablation_pipeline \
#        --model_path $model_path --clip_len $clip_len --tta \
#        --stride $test_stride --batch_size 16 --device $device \
#        --results_fp $results_fp --input_joints_type "coco" --shared_head_gru --with_limb --with_kp

# python map_eval/eval.py --pred_file $results_fp --gt_data_root $gt_data_root \
#                --split $split --dataset "sports_jump" --threshold 0.35


# model_path="$output_dir/reg_model_best.pth"
# results_fp="results/reg/teststr_best_${test_stride}_$model_name.json"
# split="test"

# echo "Model name : $model_name"

# python -u scripts/test_reg.py --dataset_root $data_path --events_dir $events_dir --ablation_pipeline \
#        --model_path $model_path --clip_len $clip_len --tta \
#        --stride $test_stride --batch_size 16 --device $device \
#        --results_fp $results_fp --input_joints_type "coco" --shared_head_gru --with_limb --with_kp

# python map_eval/eval.py --pred_file $results_fp --gt_data_root $gt_data_root \
#                --split $split --dataset "sports_jump" --threshold 0.35
