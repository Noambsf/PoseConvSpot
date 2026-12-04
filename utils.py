import json
import cv2
import os
import psutil
import torch
import numpy as np
import os.path as osp
import pandas as pd
import imageio

from scipy.signal import find_peaks

# @profile
def process_data(data, transforms):
    return [transforms(f) for f in data]

def load_json(fpath):
    with open(fpath) as fp:
        return json.load(fp)

def print_system_usage():
    mem = psutil.virtual_memory()
    print(f"Memory Usage: {mem.percent}% used, {mem.available / (1024 ** 3):.2f} GB available")

    cpu_percent = psutil.cpu_percent(interval=1)
    print(f"CPU Usage: {cpu_percent}%")
    

def save_debug_heatmap_video_reg(batch_imgs, epoch, batch_id, output_dir="debug_viz"):
    os.makedirs(output_dir, exist_ok=True)

    img = batch_imgs[0].squeeze().detach().cpu().numpy()

    img_viz = np.sum(img, axis=0)  # (T, H, W)

    video_path = osp.join(output_dir, f"epoch_{epoch}_b{batch_id}.mp4")

    with imageio.get_writer(video_path, fps=10.0, codec='libx264') as writer:
        for t in range(img_viz.shape[0]):
            frame = img_viz[t]

            # Normalization
            f_max, f_min = frame.max(), frame.min()
            if f_max > f_min:
                frame = (frame - f_min) / (f_max - f_min)

            frame_8bit = (frame * 255).astype(np.uint8)
            frame_color = cv2.applyColorMap(frame_8bit, cv2.COLORMAP_JET)
            frame_resized = cv2.resize(frame_color, (256, 256), interpolation=cv2.INTER_NEAREST)

            frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
            writer.append_data(frame_rgb)

def process_batch_preds(preds, clip_ids, preds_dict, vids_len) :

    for i, clip_id in enumerate(clip_ids) :
        clip_meta = clip_id.split('_')
        vid_id = clip_meta[0] # With player ID
        vid_len = int(vids_len[i])
        if vid_id not in preds_dict : preds_dict[vid_id] = {"vid_len" : vid_len} 
        lb = int(clip_meta[-2].replace("lb", ""))
        hb = int(clip_meta[-1].replace("hb", ""))
        preds_dict[vid_id].setdefault("preds", []).append((lb, hb, preds[i]))
    
    return preds_dict

def aggregate_preds(vid_dict) :
    vid_len = vid_dict['vid_len']
    agg_preds = np.zeros((vid_len, 2))
    counts = np.zeros((vid_len, 1))
    for clip_pred in vid_dict['preds'] :
        # Format of clip_pred : ( lb, hb, preds (array of shape (hb - lb, 2)) )
        lb = clip_pred[0]
        hb = min(clip_pred[1], vid_len)
        agg_preds[lb : hb] += clip_pred[2][:hb - lb]
        counts[lb : hb] += 1
    final_vid_preds = agg_preds / np.maximum(counts, 1)
    return final_vid_preds

def get_events(final_probs, height_threshold=0.001):

    # peaks_j, props_j = find_peaks(final_probs[:, 0], height=0.1, prominence=0.1, distance=15)
    # peaks_l, props_l = find_peaks(final_probs[:, 1], height=0.1, prominence=0.1, distance=15)
    peaks_j, props_j = find_peaks(final_probs[:, 0], height=height_threshold)
    peaks_l, props_l = find_peaks(final_probs[:, 1], height=height_threshold)
    
    events = []

    for i, j_idx in enumerate(peaks_j):
        
        j_score = props_j['peak_heights'][i]
        events.append({
            'frame' : int(j_idx),
            'label' : 'jump',
            'score' : float(j_score)
        })
            
    for k, l_idx in enumerate(peaks_l) :
        l_score = props_l['peak_heights'][k]
        events.append({
            'frame' : int(l_idx),
            'label' : 'landing',
            'score' : float(l_score)
        })

    return events

def get_events_causal_strict(final_probs, height_threshold=0.001, max_landing_lag=60, min_landing_lag=5):

    peaks_j, props_j = find_peaks(final_probs[:, 0], height=height_threshold)
    peaks_l, props_l = find_peaks(final_probs[:, 1], height=height_threshold)

    events = []

    for i, j_idx in enumerate(peaks_j):
        valid_landings = [
            l for l in peaks_l
            if min_landing_lag <= (l - j_idx) <= max_landing_lag
        ]
        
        if len(valid_landings) == 0:
            continue 

        events.append({
            'frame': int(j_idx),
            'label': 'jump',
            'score': float(props_j['peak_heights'][i])
        })

    for k, l_idx in enumerate(peaks_l):
        valid_jumps = [
            j for j in peaks_j
            if min_landing_lag <= (l_idx - j) <= max_landing_lag
        ]
        
        if len(valid_jumps) == 0:
            continue 

        events.append({
            'frame': int(l_idx),
            'label': 'landing',
            'score': float(props_l['peak_heights'][k])
        })

    return events

def store_json(fpath, obj, pretty=False):
    kwargs = {}
    if pretty:
        kwargs['indent'] = 2
        kwargs['sort_keys'] = True
    os.makedirs(osp.dirname(fpath), exist_ok=True)
    with open(fpath, 'w') as fp:
        json.dump(obj, fp, **kwargs)


def save_predictions_to_csv(targets, preds, start_frame, output_path):
    """
    Saves the ground truth and predictions frame by frame into a CSV file.
    """
    num_frames = len(preds)
    
    frames = np.arange(start_frame, start_frame + num_frames)
    data = {
        'frame': frames,
        'target_Jumping': targets[:, 0],
        'target_Landing': targets[:, 1],
        'pred_Jumping': preds[:, 0],
        'pred_Landing': preds[:, 1]
    }
    
    df = pd.DataFrame(data)
    df.to_csv(output_path, index=False, float_format='%.3f')
    print(f"Fichier CSV sauvegardé avec succès : {output_path}")

def load_pretrained_model(model, pretrained_model):
    if pretrained_model is not None:
        print('Loading pretrained model from {}'.format(pretrained_model))

        if os.path.exists(pretrained_model):
            para_state_dict = torch.load(pretrained_model)#['state_dict']

            model_state_dict = model.state_dict()

            keys = model_state_dict.keys()
            num_params_loaded = 0
            for k in keys:
                if k not in para_state_dict:
                    print("{} is not in pretrained model".format(k))
                elif list(para_state_dict[k].shape) != list(
                        model_state_dict[k].shape):
                    print(
                        "[SKIP] Shape of pretrained params {} doesn't match.(Pretrained: {}, Actual: {})"
                        .format(k, para_state_dict[k].shape,
                                model_state_dict[k].shape))
                else:
                    model_state_dict[k] = para_state_dict[k]
                    num_params_loaded += 1
            
            model.load_state_dict(model_state_dict)
            print("There are {}/{} variables loaded into {}.".format(
                num_params_loaded, len(model_state_dict),
                model.__class__.__name__))

        else:
            raise ValueError(
                'The pretrained model directory is not Found: {}'.format(
                    pretrained_model))
    else:
        print(
            'No pretrained model to load, {} will be trained from scratch.'.
            format(model.__class__.__name__))