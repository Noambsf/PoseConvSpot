import os
os.environ["NUMBA_THREADING_LAYER"]  = "omp"
os.environ["NUMBA_NUM_THREADS"]      = "1"
os.environ["OMP_NUM_THREADS"]        = "2"
os.environ["MKL_NUM_THREADS"]        = "2"
os.environ["OPENBLAS_NUM_THREADS"]   = "2"
os.environ["TORCH_NUM_THREADS"]      = "2"
# We use numba to accelerate CPU heatmap generation

import os.path as osp
import argparse
import random
import torch
import numpy as np
import matplotlib.pyplot as plt


from datasets import (
    PoseDecode, Resize, FormatShape, Collect, GeneratePoseTarget, PosePelvisHorizontalAligned
)
from datasets import PoseDatasetRegression
from tqdm import tqdm
# from torch.utils.tensorboard import SummaryWriter
from models.reg_head import UnifiedJumpRegressor_SharedHead, JumpRegressorCausal
from models.resnet3d_slowonly import ResNet3dSlowOnly
from utils import store_json, process_batch_preds, aggregate_preds, get_events_causal_strict, get_events, save_predictions_to_csv
from collections import defaultdict

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def recursive_dict() :
    return defaultdict(recursive_dict)


def parse_args():
    parser = argparse.ArgumentParser(description='Model training')

    parser.add_argument('--dataset_root',type=str, default='/mnt/hdd2/noam/SportsJumpMotion/', help='The path of dataset root')
    parser.add_argument('--model_path',type=str, default=None, help='Path of the pretrained model')
    parser.add_argument('--events_dir', type=str, default='data/sports_jump/', help='Path to the events annotations directory')

    parser.add_argument('--resnet_depth',type=int, default=50, help='ResnetDepth') 
    parser.add_argument('--causal_head_gru', action='store_true', help='Use GRU-based causal head instead of simple MLP')
    parser.add_argument('--shared_head_gru',action='store_true', help='Use same head for jump and landing (no causality)')

    parser.add_argument('--clip_len', type=int, default=100, help='Training clip length (in number of frames)')
    parser.add_argument('--stride', type=int, default=100/2, help='Clip stride for a single video')
    parser.add_argument('--with_kp', action='store_true', help='Whether to include keypoints as input features')
    parser.add_argument('--with_limb', action='store_true', help='Whether to include limb features as input features')
    parser.add_argument('--input_joints_type', type=str, default="smpl", choices=["smpl", "coco"], 
                        help="Format of input joints (default: smpl)")

    parser.add_argument('--tta', action='store_true', help="Whether to use TTA (Test-Time Temporal Augmentation)")
    parser.add_argument('--batch_size',type=int, default=16, help='batch_size')
    parser.add_argument('--device', type=str, default="cuda:0")
    
    parser.add_argument('--seed',type=int, default=26, help='random seed')
    parser.add_argument('--results_fp', type=str, default="output", help="Output results directory")
    parser.add_argument('--split', type=str, default="test", choices=['train', 'val', 'test'])
    parser.add_argument('--verbose_plot', action='store_true', 
                        help='Whether to save probability curves plots for each video')
    parser.add_argument('--save_preds_csv', action='store_true', 
                        help='Whether to save predictions for each video in a csv file')

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    device = torch.device(args.device)
    nb_joints = 17 # COCO
    with_kp = args.with_kp
    with_limb = args.with_limb

    seed = args.seed
    detect_events = True

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    left_kp = [1, 3, 5, 7, 9, 11, 13, 15]
    right_kp = [2, 4, 6, 8, 10, 12, 14, 16]
    clip_len = args.clip_len
    batch_size = args.batch_size
    stride = args.stride
    print(args)

    test_transforms = [
        PoseDecode(),
        PosePelvisHorizontalAligned(padding=(0.2, 0.2), hw_ratio=1., allow_imgpad=True),
        Resize(scale=(48, 48), keep_ratio=False), 
        GeneratePoseTarget(sigma=0.8, use_score=True, with_kp=with_kp, with_limb=with_limb),
        FormatShape(input_format='NCTHW'),
        Collect(keys=['imgs', 'target', 'frame_dir', 'full_vid_len'], meta_keys=[])
    ]

    classes = osp.join(args.events_dir, "class.txt")

    # Hard coded with our dataset here, to be adapted if another dataset is used
    joints_dir = osp.join(args.dataset_root, args.split, "joints_wham")
    if args.split == "val" : 
        joints_dir = osp.join(args.dataset_root, "validation", "joints_wham")
    else :
        joints_dir = osp.join(args.dataset_root, args.split, "joints_wham")

    resplit = any(key_pattern in args.events_dir for key_pattern in ['loao', 'cross'])
    test_dataset = PoseDatasetRegression(joints_dir=joints_dir,
                                        joints_root=args.dataset_root if resplit else None,
                                        label_file=osp.join(args.events_dir, f"{args.split}.json"),
                                        pipeline=test_transforms, classes=classes,
                                        clip_len=clip_len, stride=stride,
                                        nb_joints=nb_joints, fg_sample=None, 
                                        split=args.split, is_eval=True,
                                        input_joints_type=args.input_joints_type)
    test_loader = torch.utils.data.DataLoader(test_dataset, num_workers=8, prefetch_factor=4,
                                             batch_size=batch_size, shuffle=False,
                                             drop_last=False, pin_memory=False)  # return_list=True)


    backbone = ResNet3dSlowOnly(
        depth=args.resnet_depth,
        pretrained=None,
        in_channels=nb_joints*(int(with_kp) + int(with_limb)),
        base_channels=32,
        num_stages=3,
        out_indices=(2,),
        stage_blocks=(3, 4, 6),
        conv1_stride_s=1,
        pool1_stride_s=1,
        inflate=(0, 1, 1),
        spatial_strides=(2, 2, 2),
        temporal_strides=(1, 1, 1), 
        dilations=(1, 1, 1)
    )
    if args.causal_head_gru :
        model = JumpRegressorCausal(backbone=backbone, in_channels=512,
                                    num_layers=1).to(device)
    elif args.shared_head_gru :
        model = UnifiedJumpRegressor_SharedHead(backbone=backbone, 
                                                in_channels=512).to(device)
    else :
        raise ValueError("Please specify either --causal_head_gru or --shared_head_gru for the model architecture.")
    
    model_weights = torch.load(args.model_path, map_location='cpu')
    model.load_state_dict(model_weights)
    model.eval()

    # log_dir = osp.join(args.output_dir, "logs")
    # tb_writer = SummaryWriter(log_dir=log_dir)

    preds_dict = {}

    print("Inference...")
    if not args.tta :
        with torch.no_grad() :
            for data in tqdm(test_loader) :
                preds = model(data['imgs'].to(device).squeeze(1))
                clip_ids = data['frame_dir']
                vids_len = data['full_vid_len']
                preds_dict = process_batch_preds(preds.cpu().numpy(), clip_ids, preds_dict, vids_len)

    else  :
        # Perform TTA (Test-Time Augmentation) by flipping the input joints horizontally and averaging the predictions
        nb_channels = nb_joints*(int(with_kp) + int(with_limb))
        flip_channels_idx = list(range(nb_channels)) 
    
        if with_kp :
            for l, r in zip(left_kp, right_kp):
                flip_channels_idx[l] = r
                flip_channels_idx[r] = l

        if with_limb :
            left_limb = (0, 2, 4, 5, 6, 10, 11, 12)
            right_limb = (1, 3, 7, 8, 9, 13, 14, 15)

            for l, r in zip(left_limb, right_limb):
                if with_kp :
                    flip_channels_idx[l + 17] = r + 17
                    flip_channels_idx[r + 17] = l + 17
                else :
                    flip_channels_idx[l] = r
                    flip_channels_idx[r] = l

        with torch.no_grad():
            for data in tqdm(test_loader):
                # TTA (Test-Time Augmentation)
                imgs = data["imgs"].to(device, non_blocking=True).squeeze(1) # (B, C, T, H, W)
                
                pred_normal = model(imgs)

                imgs_flipped = torch.flip(imgs, dims=[4])
                imgs_flipped = imgs_flipped[:, flip_channels_idx, ...]
                pred_flipped = model(imgs_flipped)

                preds = (pred_normal + pred_flipped) / 2.0
                
                clip_ids = data['frame_dir']
                vids_len = data['full_vid_len']
                preds_dict = process_batch_preds(preds.cpu().numpy(), clip_ids, preds_dict, vids_len)

    predictions = []

    if args.save_preds_csv:
        csv_dir = osp.join(osp.dirname(args.results_fp), "csv_exports")
        os.makedirs(csv_dir, exist_ok=True)

    for vid_id, vid_dict in preds_dict.items() :
        final_vid_preds = aggregate_preds(vid_dict)
        num_frames = final_vid_preds.shape[0]
        # video_imgs = videos_imgs["test"][vid_id.split("/")[-2]]
        # video_frame_indices = [int(osp.splitext(img_idx)[0]) for img_idx in video_imgs]
        # v_start, v_end = min(video_frame_indices), max(video_frame_indices)

        if detect_events :
            vid_pred_events = get_events(final_vid_preds)

            # vid_pred_events = get_events_causal_strict(final_vid_preds, 
            # max_landing_lag=35, min_landing_lag=5)
            vid_pred = {'video' : vid_id, 'events' : vid_pred_events}
            predictions.append(vid_pred)


        if args.save_preds_csv or args.verbose_plot :
            final_vid_targets = np.zeros((num_frames, 2))
            gt_events = test_dataset.per_vid_labels.get(vid_id, [])
            
            if args.save_preds_csv :
                for gt in gt_events:
                    if not gt: continue
                    gt_frame, gt_label = gt
                    
                    final_vid_targets = test_dataset.add_gaussian_probs(
                        player_vid_target_probas=final_vid_targets,
                        event_frame=gt_frame,
                        window_size=test_dataset.gaussian_wsz,
                        event_type=gt_label,
                        sigma=1.5
                    )
                    
                final_vid_targets = final_vid_targets * 0.90

                clean_vid_name = "_".join(vid_id.split('/')[-3:])
                csv_path = osp.join(csv_dir, f"{clean_vid_name}_frames.csv")
                
                save_predictions_to_csv(
                    targets=final_vid_targets,
                    preds=final_vid_preds,
                    start_frame=0,
                    output_path=csv_path
                )

        if args.verbose_plot:
            plt.figure(figsize=(15, 5))
            plt.plot(final_vid_preds[:, 0], label='Jump Prob', color='blue', alpha=0.7)
            plt.plot(final_vid_preds[:, 1], label='Landing Prob', color='green', alpha=0.7)
            plt.axhline(y=0.35, color='gray', linestyle=':', label='Threshold 0.35') # Mis à jour à 0.35 !

            if detect_events:
                for event in vid_pred_events:
                    frame = event['frame']
                    label = event['label']
                    score = event['score']
                    color = 'red' if label == 'jump' else 'blue'
                    if score > 0.35 :
                        plt.axvline(x=frame, color=color, linestyle='--', alpha=0.5)
                        plt.text(frame, score + 0.05, f"{score:.4f}", color=color, fontsize=9, rotation=90)
            
            added_gt_jump, added_gt_landing = False, False
            for gt in gt_events:
                if not gt: continue
                gt_frame, gt_label = gt
                if gt_label == 'jump':
                    color = 'cyan'
                    legend_lbl = 'GT: Jump' if not added_gt_jump else "_nolegend_"
                    added_gt_jump = True
                else:
                    color = 'magenta'
                    legend_lbl = 'GT: Landing' if not added_gt_landing else "_nolegend_"
                    added_gt_landing = True
                plt.axvline(x=gt_frame, color=color, linestyle='-', linewidth=2, alpha=0.8, label=legend_lbl)

            clean_vid_name = "_".join(vid_id.split('/')[-3:])
            plt.title(f"Probability curves for {clean_vid_name}")
            plt.xlabel("Frames")
            plt.ylabel("Probability")
            plt.ylim(-0.1, 1.1)
            plt.legend(loc='upper right')
            plt.grid(True, alpha=0.3)
            
            plots_dir = osp.join(osp.dirname(args.results_fp), "plots", osp.basename(args.results_fp).split(".json")[0])
            os.makedirs(plots_dir, exist_ok=True)
            plot_path = osp.join(plots_dir, f"{clean_vid_name}_curve.png")
            plt.savefig(plot_path, bbox_inches='tight')
            plt.close()

    # Sauvegarde finale du JSON global
    store_json(args.results_fp, predictions, pretty=True)
    print("Saved JSON prediction file at {}".format(args.results_fp))