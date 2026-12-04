#!/usr/bin/env bash

set -e

data_path="/mnt/ssd1/noam/SportsJumpMotion/" # Data root dir (joints)
model_path="output/reg/limbkpts_shared_head_gru/reg_model_best.pth"
gt_data_root="data" # GT annotations json file root dir
dataset=sports_jump #_sz0.1
events_dir="${gt_data_root}/${dataset}"

clip_len=100
test_stride=50
device="cuda:0"
split="test"


model_path="output/reg/$model_name/reg_model_${type}.pth"
results_fp="results/reg/teststr_${test_stride}_limbkpts.json"

export PYTHONPATH=$PYTHONPATH:.

echo "Model name : $model_name"

python -u scripts/test_reg.py --dataset_root $data_path --split $split --events_dir $events_dir \
       --model_path $model_path --clip_len $clip_len --stride $test_stride \
       --batch_size 16 --device "$device" --results_fp $results_fp --tta \
       --input_joints_type "coco" --shared_head_gru --with_limb --with_kp #--save_preds_csv #--verbose_plot  


python map_eval/eval.py --pred_file $results_fp --gt_data_root $gt_data_root \
               --split $split --dataset "$dataset" --threshold 0.35 --tolerances 1 2 3 4 #--nms_window 2

echo "Évaluation terminée."