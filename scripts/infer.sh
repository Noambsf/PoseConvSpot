#!/usr/bin/env bash

set -e

# video_name="volley_val_video_sample_25fps"
# joints_fp="visual_results/joints_${video_name}.pkl"
# video_name="basketball60" #7
# match_name="match11"
# seq_name="seq_22100_22395"
match_name="match35"
seq_name="seq_60465_60575"
dataset_root_dir="../Datasets/merge_local_volleyball_dataset/test"
joints_fp="${dataset_root_dir}/${match_name}/joints_wham/${seq_name}/${seq_name}.pkl"


model_path="output/reg/corrval/limbkpts_shared_head_gru/reg_model_best.pth"
# results_fp="visual_results/infer_${seq_name}.json"
results_fp="./visual_results/pred_jumps/${match_name}/${seq_name}/${seq_name}_events.json" # Events results fp
jumps_res_fp="./visual_results/pred_jumps/${match_name}/${seq_name}/${seq_name}_jumps.json" # Jumps results fp


clip_len=100
inference_stride=50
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
video_fp="${dataset_root_dir}/${match_name}/frame/${seq_name}/${seq_name}.mp4"
tracks_fp="${dataset_root_dir}/${match_name}/eiou_tracklets/${seq_name}/${seq_name}_tracks.txt"
# output_fp="${dataset_root_dir}/${match_name}/pred_jumps/${seq_name}/${seq_name}.mp4"
output_fp="./visual_results/pred_jumps/${match_name}/${seq_name}/${seq_name}.mp4"

python -u scripts/visualize_jumps.py \
        --video_fp "$video_fp" \
        --pred_events_fp "$results_fp" \
        --tracking_fp "$tracks_fp" \
        --output_fp "$output_fp"