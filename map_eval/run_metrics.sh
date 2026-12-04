#!/bin/bash

FRAME_DIR="/mnt/ssd1/noam/SportsJumpMotion/"

# Kpts + limb
# RESULTS_DIR="../results/reg/teststr_best_50_use_noevents_tracks_epochs80_training_corrval_seed27_pelvhoriz_focal2p0_limbkpts_shared_head_gru_lr1em4_al1.0_cl100_str60_wd5e3_do4"
# RESULTS_DIR="../results/reg/teststr_best_50_use_noevents_tracks_training_corrval_seed26_pelvhoriz_focal2p0_limbkpts_shared_head_gru_lr1em4_al1.0_cl100_str60_wd5e3_do4"
# RESULTS_DIR="../results/reg/teststr_best_50_use_noevents_tracks_epochs90_training_corrval_seed25_pelvhoriz_focal2p0_limbkpts_shared_head_gru_lr1em4_al1.0_cl100_str60_wd5e3_do4"

# Kpts only
# RESULTS_DIR="../results/reg/teststr_best_50_corrval_seed27_pelvhoriz_focal2p0_kptsonly_shared_head_gru_lr1em4_al1.0_cl100_str60_wd5e3_do4"
# RESULTS_DIR="../results/reg/teststr_best_50_corrval_seed26_pelvhoriz_focal2p0_kptsonly_shared_head_gru_lr1em4_al1.0_cl100_str60_wd5e3_do4"

# Limb only
# RESULTS_DIR="../results/reg/teststr_best_50_str60_corrval_seed27_pelvhoriz_focal2p0_limbonly_shared_head_gru_lr1em4_al1.0_cl100_str60_wd5e3_do4"
# RESULTS_DIR="../results/reg/teststr_best_50_str60_corrval_seed25_pelvhoriz_focal2p0_limbonly_shared_head_gru_lr1em4_al1.0_cl100_str60_wd5e3_do4"
RESULTS_DIR="../results/reg/teststr_best_50_str60_corrval_seed26_pelvhoriz_focal2p0_limbonly_shared_head_gru_lr1em4_al1.0_bt0.0_cl100_str60_wd5e3_do4"


GT_DATA_ROOT="../data/"
SPLIT="test"

# python test_e2e.py $MODEL_PATH $FRAME_DIR --split $SPLIT --save_as "$RESULTS_DIR" --dataset "sports_jump"

# python eval.py "$RESULTS_DIR.json" --split $SPLIT --dataset "sports_jump"
python eval.py --pred_file "$RESULTS_DIR.json" --gt_data_root $GT_DATA_ROOT \
               --split $SPLIT --dataset "sports_jump" --threshold 0.35