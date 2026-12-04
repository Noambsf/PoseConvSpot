import os
os.environ["NUMBA_THREADING_LAYER"]  = "omp"
os.environ["NUMBA_NUM_THREADS"]      = "1"
os.environ["OMP_NUM_THREADS"]        = "2"
os.environ["MKL_NUM_THREADS"]        = "2"
os.environ["OPENBLAS_NUM_THREADS"]   = "2"
os.environ["TORCH_NUM_THREADS"]      = "2"
# We use numba to accelerate CPU heatmap generation

import os.path as osp
import cv2
import argparse
import random
# from datasets.pose_dataset import PoseDataset
import torch
import torch.nn.functional as F
import numpy as np
# import torch.cuda.nvtx as nvtx

from datasets import (
    PoseDecode, Resize, Flip, FormatShape, Collect, GeneratePoseTarget, RandomKeypointNoise, RandomDropJoints,
    RandomTemporalCrop, PosePelvisHorizontalAligned
)
from datasets import RepeatDataset, PoseDatasetRegression
# from timer import calculate_eta
from precise_bn import do_preciseBN_reg
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
from torch.optim.lr_scheduler import LinearLR, CosineAnnealingLR, SequentialLR

from models.reg_head import UnifiedJumpRegressor_SharedHead, JumpRegressorCausal, SoftFocalLoss
from models.resnet3d_slowonly import ResNet3dSlowOnly
# from models.resnet3d_slowfast import ResNet3dSlowFast
from utils import save_debug_heatmap_video_reg
from utils import process_batch_preds, aggregate_preds, get_events, load_json
from map_eval.util.score import compute_mAPs
from collections import defaultdict

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def get_grad_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.detach().data.norm(2)
            total_norm += param_norm.item() ** 2
    total_norm = total_norm ** 0.5
    return total_norm

def recursive_dict() :
    return defaultdict(recursive_dict)


def parse_args():
    parser = argparse.ArgumentParser(description='Model training')

    parser.add_argument('--dataset_root',type=str, default='/mnt/hdd2/noam/SportsJumpMotion/', help='The path of dataset root')
    parser.add_argument('--events_dir', type=str, default='data/sports_jump/', help='Path to the events annotations directory')
    parser.add_argument('--pretrained',type=str, default=None, help='The pretrained of model')
    parser.add_argument('--output_dir', type=str, default="output", help="Output weights root directory")

    parser.add_argument('--clip_len', type=int, default=100, help='Training clip length (in number of frames)')
    parser.add_argument('--stride', type=int, default=60, help='Clip stride for a single video')
    parser.add_argument('--max_jitter', type=int, default=20, help='Maximum jitter for temporal cropping')
    parser.add_argument('--fg_sample',type=float, default=None, help='Foreground samples Ratio (between 0 and 1)')

    parser.add_argument('--with_kp', action='store_true', help='Whether to include keypoints as input features')
    parser.add_argument('--with_limb', action='store_true', help='Whether to include limb features as input features')

    parser.add_argument('--resnet_depth',type=int, default=50, help='ResnetDepth')
    parser.add_argument('--causal_head_gru',action='store_true', help='Use Causal head with GRU instead of simple MLP')
    parser.add_argument('--shared_head_gru',action='store_true', help='Use the same head for jump and landing (no causality)')
    
    parser.add_argument('--batch_size',type=int, default=16, help='batch_size')
    parser.add_argument('--max_epochs',type=int, default=100, help='max_epochs')
    parser.add_argument('--warmup_epochs',type=int, default=0, help='warmup epochs')
    parser.add_argument('--weight_decay',type=float, default=5e-5, help='Weight Decay')
    parser.add_argument('--lr',type=float, default=3e-4, help='Learning_rate')
    parser.add_argument('--eta_min',type=float, default=1e-6, help='Learning rate eta_min')
    parser.add_argument('--dropout',type=float, default=0.2, help='Dropout ratio')

    parser.add_argument('--val_interval',type=int, default=3, help='Validation every val_interval epochs')
    parser.add_argument('--start_val_epoch',type=int, default=0, help='Validation starts after start_val_epoch')
    parser.add_argument('--mAP_val', action='store_true', help='Compute mAP for validation')

    parser.add_argument('--focal_gamma', type=float, default=2.0, help="Focal loss gamma parameter")
    parser.add_argument('--focal_alpha', type=float, default=0.25, help="Focal loss alpha parameter")
    
    parser.add_argument('--seed',type=int, default=26, help='random seed')
    parser.add_argument('--num_workers', type=int, default=16)
    parser.add_argument('--device', type=str, default="cuda:0")
    parser.add_argument('--debug', action="store_true")
    parser.add_argument('--input_joints_type', type=str, default="smpl", choices=["smpl", "coco"], 
                        help="Format of input joints (default: smpl)")

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    device = torch.device(args.device)
    nb_joints = 17 # COCO
    seed = args.seed

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    with_kp = args.with_kp
    with_limb = args.with_limb
    clip_len = args.clip_len
    max_jitter = args.max_jitter

    detect_events = True
    tolerances = [1, 2, 3, 4]
    left_kp = [1, 3, 5, 7, 9, 11, 13, 15]
    right_kp = [2, 4, 6, 8, 10, 12, 14, 16]
    kwargs = {}
    if tolerances is not None:
        kwargs['tolerances'] = tolerances
    print(args)
    

    transforms = [
            PoseDecode(),
            RandomTemporalCrop(clip_len=clip_len),
            PosePelvisHorizontalAligned(padding=(0.1, 0.3), hw_ratio=1., allow_imgpad=True),
            Resize(scale=(48, 48), keep_ratio=False),
            RandomKeypointNoise(p=0.5, noise_std=0.5),
            RandomDropJoints(p=0.3, max_drop=2),
            Flip(flip_ratio=0.5, left_kp=left_kp, right_kp=right_kp),
            # Rotate(rotate_ratio=0.5, max_angle=10.0),
            GeneratePoseTarget(sigma=0.8, use_score=True, with_kp=with_kp, with_limb=with_limb),
            FormatShape(input_format='NCTHW'),
            Collect(keys=['imgs', 'target', 'frame_dir'], meta_keys=[])
        ]

    val_transforms = [
            PoseDecode(),
            PosePelvisHorizontalAligned(padding=(0.2, 0.2), hw_ratio=1., allow_imgpad=True),
            Resize(scale=(48, 48), keep_ratio=False), 
            GeneratePoseTarget(sigma=0.8, use_score=True, with_kp=with_kp, with_limb=with_limb),
            FormatShape(input_format='NCTHW'),
            Collect(keys=['imgs', 'target', 'frame_dir', 'full_vid_len'], meta_keys=[])
        ]


    print("Train transforms")
    print(transforms)
    print("Val Transforms")
    print(val_transforms)

    classes = osp.join(args.events_dir, "class.txt")
    sub_dataset = PoseDatasetRegression(joints_dir=osp.join(args.dataset_root, "train", "joints_wham"),
                                        label_file=osp.join(args.events_dir, "train.json"),
                                        pipeline=transforms, classes=classes,
                                        clip_len=clip_len, stride=args.stride, max_jitter=max_jitter,
                                        nb_joints=nb_joints, fg_sample=args.fg_sample, 
                                        split="train", is_eval=False, 
                                        input_joints_type=args.input_joints_type)
    dataset = RepeatDataset(dataset=sub_dataset, times=1)


    val_dataset = PoseDatasetRegression(joints_dir=osp.join(args.dataset_root, "validation", "joints_wham"),
                                        label_file=osp.join(args.events_dir, "val.json"),
                                        pipeline=val_transforms, classes=classes,
                                        clip_len=clip_len, stride=clip_len//2,
                                        nb_joints=nb_joints, fg_sample=None, 
                                        split="val", is_eval=True, 
                                        input_joints_type=args.input_joints_type)

    backbone = ResNet3dSlowOnly(
        depth=args.resnet_depth,
        pretrained=None,
        in_channels=nb_joints*(int(with_kp) + int(with_limb)), # 17 keypoints * (with_kp + with_limb)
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

    if args.causal_head_gru: 
        model = JumpRegressorCausal(backbone=backbone, in_channels=512, num_layers=1,
                                    dropout_ratio=args.dropout).to(device)
    elif args.shared_head_gru :
        model = UnifiedJumpRegressor_SharedHead(backbone=backbone, in_channels=512, 
                                    dropout_ratio=args.dropout).to(device)
    else :
        raise NotImplementedError("Please specify a valid model head type")

    batch_size = args.batch_size
    train_loader = torch.utils.data.DataLoader(
        dataset,
        num_workers=args.num_workers, 
        prefetch_factor=2,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        pin_memory=True,
        worker_init_fn=seed_worker,
        # return_list=True,
    )

    iters_per_epoch = len(train_loader)
    val_loader = torch.utils.data.DataLoader(val_dataset, num_workers=args.num_workers, prefetch_factor=2,
                                             batch_size=batch_size, shuffle=False,
                                             drop_last=False)  # return_list=True)

    criterion = SoftFocalLoss(gamma=args.focal_gamma, alpha=args.focal_alpha)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, 
                                  weight_decay=args.weight_decay)
    max_epochs = args.max_epochs
    warmup_epochs = args.warmup_epochs

    if args.warmup_epochs > 0 :
        main_epochs = max_epochs - warmup_epochs
        scheduler_warmup = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
        scheduler_cosine = CosineAnnealingLR(optimizer, T_max=main_epochs, eta_min=args.eta_min)
        lr_scheduler = SequentialLR(optimizer, schedulers=[scheduler_warmup, scheduler_cosine], milestones=[warmup_epochs])
    else :
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=args.eta_min)

    log_dir = osp.join(args.output_dir, "logs")
    tb_writer = SummaryWriter(log_dir=log_dir)

    best_mse = 1e6
    bestMAP = 0.0

    epoch = 0
    global_step = 0

    while epoch <= max_epochs:

        model.train()
        total_loss = 0
        pbar = tqdm(train_loader)
        for data in pbar:
            optimizer.zero_grad()
            input = data["imgs"].to(device, non_blocking=True).squeeze(1)
            pred = model(input)
            loss = criterion(pred, data["target"].to(device, non_blocking=True).squeeze(1))
            if args.debug :
                save_debug_heatmap_video_reg(data["imgs"], epoch, global_step, "debug_viz")
            loss.backward()

            optimizer.step()
            total_loss += loss.item()

        lr_scheduler.step()
        tb_writer.add_scalar('Train/Learning_Rate', optimizer.param_groups[0]['lr'], epoch)

        epoch_loss = total_loss/len(train_loader)
        tb_writer.add_scalar('Train/Epoch_Avg_Loss', epoch_loss, epoch)
        print(f"Average loss epoch {epoch}: {epoch_loss:.6f}")

        if epoch % 3 == 0:
            do_preciseBN_reg(
                model, train_loader, device,
                num_iters=min(100, len(train_loader)))

        # Validation
        if epoch % args.val_interval == 0 and epoch >= args.start_val_epoch:
            model.eval()
            preds_dict = {}
            all_val_preds = []
            all_val_targets = []

            print("Inference...")
            
            with torch.no_grad() :
                for data in tqdm(val_loader) :
                    preds = model(data['imgs'].to(device, non_blocking=True).squeeze(1))
                    all_val_targets.append(data['target'].to(device, non_blocking=True).squeeze(1))
                    all_val_preds.append(preds)

                    clip_ids = data['frame_dir']
                    vids_len = data['full_vid_len']
                    preds_dict = process_batch_preds(preds.cpu().numpy(), clip_ids, preds_dict, vids_len)


            print("Processing predictions for mAP evaluation")
            predictions = []
            for vid_id, vid_dict in tqdm(preds_dict.items()) :
                final_vid_preds = aggregate_preds(vid_dict)

                if detect_events :
                    vid_pred_events = get_events(final_vid_preds)
                    vid_pred = {'video' : vid_id, 'events' : vid_pred_events}
                    predictions.append(vid_pred)
            
            truth = load_json(os.path.join(args.events_dir, "val.json"))

            print('\n=== Results on {} (w/o NMS) ==='.format("val"))
            # Unpack both returned values
            mAPs_list, returned_tols = compute_mAPs(truth, predictions, **kwargs)

            for i, tol in enumerate(returned_tols):
                tb_writer.add_scalar(f'Val/mAP{returned_tols[i]}', mAPs_list[i], epoch)

            # Early stopping based on mAP3
            # if mAPs_list[-2] > bestMAP:
            #     bestMAP = mAPs_list[-2]
            #     torch.save(model.state_dict(), os.path.join(args.output_dir, 'reg_model_best.pth'))
            #     print(f"Saved model at epoch {epoch} with mAP@{returned_tols[-2]}={mAPs_list[-2]:.4f}.")
            if np.mean(mAPs_list) > bestMAP:
                bestMAP = np.mean(mAPs_list)
                torch.save(model.state_dict(), os.path.join(args.output_dir, 'reg_model_best.pth'))
                print(f"Saved model at epoch {epoch} with mAP@{returned_tols[-2]}={mAPs_list[-2]:.4f}.")

            print("Processing predictions for Loss validation evaluation")
            y_val_preds = torch.cat(all_val_preds, dim=0)
            y_val_targets = torch.cat(all_val_targets, dim=0)
            
            loss_jumping = criterion(y_val_preds[:, :, 0], y_val_targets[:, :, 0].to(device))
            loss_landing = criterion(y_val_preds[:, :, 1], y_val_targets[:, :, 1].to(device))
            total_loss = ((loss_jumping + loss_landing)/2).item()
            tb_writer.add_scalar('Val/Jump_Loss', loss_jumping, epoch)
            tb_writer.add_scalar('Val/Land_Loss', loss_landing, epoch)
            tb_writer.add_scalar('Val/Total_Loss', total_loss, epoch)
                
        epoch += 1

        torch.save(model.state_dict(), os.path.join(args.output_dir, 'reg_model_last.pth'))
        print("Saved last epoch model.")
