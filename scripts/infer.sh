#!/usr/bin/env bash

set -e

# Input and results paths
demo_folder="demo"
vid_name="basketball_demo"
joints_fp="${demo_folder}/${vid_name}_joints.pkl"
results_fp="${demo_folder}/${vid_name}_events.json" # Events results fp
jumps_res_fp="${demo_folder}/${vid_name}_jumps.json" # Jumps results fp

clip_len=100
inference_stride=50
model_path="ckpts/reg/limbkpts_full_dataset/reg_model_best.pth"
device="cuda:0"

export PYTHONPATH=$PYTHONPATH:.

python -u scripts/infer.py --joints_fp $joints_fp \
       --model_path $model_path --shared_head_gru --clip_len $clip_len  \
       --stride $inference_stride --batch_size 4 --device $device \
       --results_fp $results_fp --input_joints_type "coco" \
       --with_kp --with_limb --detection_threshold 0.35 --tta #--verbose_plot

python -u scripts/get_jumps_bounds.py \
       --input_json $results_fp --output_json $jumps_res_fp

# Video visualization
vid_path="${demo_folder}/${vid_name}.mp4"
output_fp="./${demo_folder}/${vid_name}_inference_viz.mp4"

python -u scripts/visualize_jumps.py \
        --video_fp "$vid_path" \
        --pred_events_fp "$results_fp" \
        --joints_fp "$joints_fp" \
        --output_fp "$output_fp"