import os.path as osp
import pickle
import json
import random

import numpy as np
from tqdm import tqdm

from datasets.base import BaseDataset
from datasets.utils import from_smpl_to_coco
from collections import defaultdict

def recursive_dict() :
    return defaultdict(recursive_dict)

def load_json(fpath):
    with open(fpath) as fp:
        return json.load(fp)
    
def load_text(fpath):
    lines = []
    with open(fpath, 'r') as fp:
        for l in fp:
            l = l.strip()
            if l:
                lines.append(l)
    return lines
    
def load_classes(file_name):
    return {x: i + 1 for i, x in enumerate(load_text(file_name))}


# class PoseDataset(BaseDataset):
#     """Pose dataset for action recognition.

#     The dataset loads pose and apply specified transforms to return a
#     dict containing pose information.

#     The ann_file is a pickle file, the json file contains a list of
#     annotations, the fields of an annotation include frame_dir(video_id),
#     total_frames, label, kp, kpscore.

#     Args:
#         ann_file (str): Path to the annotation file.
#         pipeline (list[dict | callable]): A sequence of data transforms.
#         split (str | None): The dataset split used. Only applicable to UCF or
#             HMDB. Allowed choiced are 'train1', 'test1', 'train2', 'test2',
#             'train3', 'test3'. Default: None.
#         valid_ratio (float | None): The valid_ratio for videos in KineticsPose.
#             For a video with n frames, it is a valid training sample only if
#             n * valid_ratio frames have human pose. None means not applicable
#             (only applicable to Kinetics Pose). Default: None.
#         box_thr (str | None): The threshold for human proposals. Only boxes
#             with confidence score larger than `box_thr` is kept. None means
#             not applicable (only applicable to Kinetics Pose [ours]). Allowed
#             choices are '0.5', '0.6', '0.7', '0.8', '0.9'. Default: None.
#         class_prob (dict | None): The per class sampling probability. If not
#             None, it will override the class_prob calculated in
#             BaseDataset._init__(). Default: None.
#         **kwargs: Keyword arguments for ``BaseDataset``.
#     """

#     def __init__(self,
#                  ann_file,
#                  pipeline,
#                  split=None,
#                  valid_ratio=None,
#                  box_thr=None,
#                  class_prob=None,
#                  pkl=True,
#                  **kwargs):
#         modality = 'Pose'
#         # split, applicable to ucf or hmdb
#         self.split = split
#         self.pkl = pkl

#         super().__init__(
#             ann_file, pipeline, start_index=0, modality=modality, **kwargs)

#         # box_thr, which should be a string
#         self.box_thr = box_thr
#         if self.box_thr is not None:
#             assert box_thr in ['0.5', '0.6', '0.7', '0.8', '0.9']

#         # Thresholding Training Examples
#         self.valid_ratio = valid_ratio
#         if self.valid_ratio is not None:
#             assert isinstance(self.valid_ratio, float)
#             if self.box_thr is None:
#                 self.video_infos = self.video_infos = [
#                     x for x in self.video_infos
#                     if x['valid_frames'] / x['total_frames'] >= valid_ratio
#                 ]
#             else:
#                 key = f'valid@{self.box_thr}'
#                 self.video_infos = [
#                     x for x in self.video_infos
#                     if x[key] / x['total_frames'] >= valid_ratio
#                 ]
#                 if self.box_thr != '0.5':
#                     box_thr = float(self.box_thr)
#                     for item in self.video_infos:
#                         inds = [
#                             i for i, score in enumerate(item['box_score'])
#                             if score >= box_thr
#                         ]
#                         item['anno_inds'] = np.array(inds)

#         if class_prob is not None:
#             self.class_prob = class_prob

#         print(f'{len(self)} videos remain after valid thresholding')

#     def load_annotations(self):
#         """Load annotation file to get video information."""
#         if self.pkl==True :
#             assert self.ann_file.endswith('.pkl')
#             return self.load_pkl_annotations()
#         else : 
#             assert type(self.ann_file) == dict
#             return self.ann_file

#     def load_pkl_annotations(self):
#         with open(self.ann_file, "rb") as f:
#             data = pickle.load(f)

#         if self.split:
            
#             split, data = data['split'], data['annotations']
#             identifier = 'filename' if 'filename' in data[0] else 'frame_dir'
#             data = [x for x in data if x[identifier] in split[self.split]]

#         for item in data:
#             # Sometimes we may need to load anno from the file
#             if 'filename' in item:
#                 item['filename'] = osp.join(self.data_prefix, item['filename'])
#             if 'frame_dir' in item:
#                 item['frame_dir'] = osp.join(self.data_prefix,
#                                              item['frame_dir'])
#         # print(data[0])
#         # exit(0)
#         return data
    
class PoseDatasetRegression(BaseDataset):

    def __init__(self,
                 joints_dir, # Only for training and evaluation, not inference
                 label_file,
                 pipeline,
                 classes,
                 clip_len,
                 stride,
                 max_jitter=0,
                 nb_joints=17,
                 gaussian_wsz=7,
                 fg_sample=None, # Between 0 and 1
                 joints_root=None,
                 split=None,
                 seed=26,
                 input_joints_type="smpl",
                 is_eval=False,
                 is_inference=False,
                 joints_fp=None, # Only for inference
                 **kwargs):
        modality = 'Pose'

        self.joints_dir = joints_dir
        self.joints_root = joints_root
        self.nb_joints = nb_joints
        self.input_joints_type = input_joints_type
        self.split = split
        self.is_eval = is_eval or is_inference
        self.class_dict = classes
        self.is_inference = is_inference
        random.seed(seed)

        self.clip_len = clip_len
        self.stride = stride
        self.max_jitter = max_jitter if not is_eval else 0
        self.extract_len = self.clip_len + self.max_jitter
        self.gaussian_wsz = gaussian_wsz
        self.fg_sample = fg_sample if not is_eval else None

        self.label_file = label_file
        # Inference mode: we don't have labels, but we need to load the joints file and create fake keys for each player
        if self.is_inference :
            self.labels = []

            assert joints_fp is not None, "Player joints are necessary in inference mode"
            self.joints_fp_inference = joints_fp
            
            with open(joints_fp, "rb") as file:
                vid_joints = pickle.load(file)
            
            # Extract all unique player IDs
            unique_player_ids = set()
            vid_len = len(vid_joints.keys()) - 2
            for frame_idx in range(vid_len):
                if frame_idx in vid_joints:
                    for k in vid_joints[frame_idx].keys():
                        if isinstance(k, int):  # Filter 'fps' and 'img_shape' keys
                            unique_player_ids.add(k)
            print(f"unique_player_ids : {unique_player_ids}")
            
            self.per_vid_labels = {}          
            for player_id in unique_player_ids:
                fake_vid_id = f"inference/video/{player_id}"
                self.per_vid_labels[fake_vid_id] = [[]]  # No GT events

        # Training and evaluation mode: we load the labels and group them by video
        else : 
            assert label_file is not None, "label_file must be provided for training and evaluation"
            self.labels = load_json(label_file)
            self.video_idxs = {x['video']: i for i, x in enumerate(self.labels)}
            # Group labels per video
            self.per_vid_labels = {} 
            for x in self.labels:
                if len(x['events']) == 0 :     
                    self.per_vid_labels.setdefault(x["video"], []).append([])
                else :
                    for event in x['events']:
                        self.per_vid_labels.setdefault(x["video"], []).append((event['frame'], event['label']))
            

        # print(f'{len(self)} clips loaded for {self.split} set')    
        super().__init__(
        joints_dir, pipeline, start_index=0, modality=modality, **kwargs)

    def load_annotations(self):
            annotations = []
            dataset_clips = self.get_dataset_clips()
            for vid_clips in dataset_clips:
                for clip in vid_clips:
                    annotations.append(clip)

            # Sample in the case of excessive background clips, only for training
            # In practice, fg_sample is set to None with the Soft Focal Loss
            if self.fg_sample is not None and 0 < self.fg_sample <= 1 :
                fg_idxs = [i for i, a in enumerate(annotations) if a['target'].any() > 0]
                bg_idxs = [i for i, a in enumerate(annotations) if not a['target'].any() > 0]
                # ratio = fg / (fg + bg) => bg = fg * (1 - ratio) / ratio
                n_bg = int(len(fg_idxs) * (1 - self.fg_sample) / self.fg_sample)
                n_bg = min(n_bg, len(bg_idxs))
                sampled_bg_idxs = random.sample(bg_idxs, n_bg)
                final_idxs = fg_idxs + sampled_bg_idxs
                random.shuffle(final_idxs)
                
                annotations = [annotations[i] for i in final_idxs]
                print(f"Sampling : {len(fg_idxs)} FG and {len(sampled_bg_idxs)} BG (Total: {len(annotations)})")
            else :
                fg_idxs = [i for i, a in enumerate(annotations) if a['target'].any() > 0]
                bg_idxs = [i for i, a in enumerate(annotations) if not a['target'].any() > 0]
                print(f"FG samples : {len(fg_idxs)} and {len(bg_idxs)} BG (Total: {len(annotations)})")


            print(f"Total number of clips : {len(annotations)}")
            return annotations

    def get_dataset_clips(self) :
        clips = []
        # With foreground videos :
        print(f"Building {self.split} dataset")
        for vid_id, vid_events in tqdm(self.per_vid_labels.items()) :
            vid_clips = self.get_player_clips(vid_id, vid_events) 
            clips.append(vid_clips)
        return clips

    def get_player_clips(self, vid_id, vid_events) :

        anno_template = {
            "frame_dir": "", "person_id": -1, "lower_bound": -1, "higher_bound": -1,
            "img_shape": None, "split": self.split, "num_clips" : 1,
            "keypoint": np.zeros((1, self.extract_len, self.nb_joints, 2)),
            "keypoint_score": np.zeros((1, self.extract_len, self.nb_joints)), # Hmm
            "target": np.zeros((1, self.extract_len, len(self.class_dict))),
            "total_frames": self.extract_len, "clip_len" : self.clip_len, "full_vid_len" : None
        }

        # Hardcoded for SportsJumpMotion dataset
        vid_meta = vid_id.split('/') # 'train/images/Basketball/basketball1/3'
        sport = vid_meta[-3]
        vid_name = vid_meta[-2]
        player_id = int(vid_meta[-1])
        vid_joints = self.load_vid_joints(sport, vid_name, vid_id=vid_id)
        # print(f"Video {vid_id} loaded with {len(vid_joints.keys())-2} frames and events at {[e[0] for e in vid_events]}")
        img_shape = vid_joints["img_shape"]
        vid_len = len(vid_joints.keys()) - 2 # -2 because 'img_shape' and 'fps' are also in the joints keys
        player_vid_joints, player_vid_joints_score = self.get_player_joints(vid_joints, vid_len, player_id) # Performs padding
        clips_bounds = self.get_clips_bounds(vid_len)
        player_clips = []

        for clip_bound in clips_bounds :
            
            lower_bound = clip_bound[0]
            higher_bound = clip_bound[1]
            pad_frames = []
            if higher_bound > vid_len :
                pad_frames.extend([frame_idx for frame_idx in range(vid_len, higher_bound)])
                pad_frames.extend([frame_idx for frame_idx in range(lower_bound, vid_len) 
                                    if player_id not in vid_joints[frame_idx].keys()])
            else :
                pad_frames.extend([frame_idx for frame_idx in range(lower_bound, higher_bound) 
                                if player_id not in vid_joints[frame_idx].keys()])

            if len(pad_frames) > 0.6*self.extract_len and not self.is_eval : # Can be changed
                continue
            else :
                clip_joints = np.array(player_vid_joints[lower_bound:higher_bound], dtype=np.float32)
                clip_scores = np.array(player_vid_joints_score[lower_bound:higher_bound], dtype=np.float32)
                if higher_bound > vid_len : 
                    clip_joints = np.pad(clip_joints, ((0, higher_bound - vid_len), (0, 0), (0, 0)), mode='constant', 
                                          constant_values=0)#np.nan)
                    clip_scores = np.pad(clip_scores, ((0, higher_bound - vid_len), (0, 0)), mode='constant', 
                                          constant_values=0)

                if len(vid_events[0]) > 0 :
                    clip_target = self.get_clip_targets(vid_events, lower_bound, higher_bound)
                else :
                    clip_target = np.zeros(shape=(higher_bound-lower_bound, 2))

                assert clip_target.shape[0] == clip_joints.shape[0], (clip_target.shape, clip_joints.shape)

                # Get formatted annotation
                clip_anno = anno_template.copy()
                frame_dir = f'{vid_id}_lb{lower_bound}_hb{higher_bound}'
                clip_anno.update({
                    "frame_dir" : frame_dir, "person_id" : player_id, "lower_bound" : lower_bound,
                    "higher_bound" : higher_bound, "keypoint" : np.expand_dims(clip_joints, axis=0), 
                    "keypoint_score" : np.expand_dims(clip_scores, axis=0), 
                    "target" : np.expand_dims(clip_target, axis=0), "img_shape" : img_shape, "full_vid_len" : vid_len,
                })
                player_clips.append(clip_anno)

        return player_clips
    
    def get_clip_targets(self, vid_events, lower_bound, higher_bound) :

        player_vid_target = np.zeros(shape=(higher_bound-lower_bound, 2))
        for event in vid_events :
            event_frame = event[0]
            if event_frame < lower_bound or event_frame > higher_bound : 
                continue
            relative_event_frame = event_frame - lower_bound
            label = event[1]
            player_vid_target = self.add_gaussian_probs(player_vid_target, relative_event_frame, 
                                                        self.gaussian_wsz, label, sigma=1.5)
        return player_vid_target*0.9 # TODO : change hardcoding, add argument

    def get_clips_bounds(self, vid_len) :
        """
        Returns a list of tuples indicating the lower and higher bound of all video's clips.
        The lower bound indexed frame will be part of the clip, not the higher bound.
        """
        clips_bounds = []
        lower_bound = 0
        while lower_bound < vid_len :
            higher_bound = lower_bound + self.extract_len
            clips_bounds.append((lower_bound, higher_bound))
            lower_bound += self.stride
        return clips_bounds

    def load_vid_joints(self, sport, vid_name, vid_id=None) :
        if self.is_inference:
            with open(self.joints_fp_inference, "rb") as file:
                vid_joints = pickle.load(file)
            return vid_joints
        else :
            # joints_fp = osp.join(self.joints_dir, sport, vid_name + ".pkl")
            if vid_id is not None and self.joints_root is not None : 
                split = vid_id.split('/')[-5]
                joints_fp = osp.join(self.joints_root, split, "joints_wham", sport, vid_name + ".pkl")
            else :
                joints_fp = osp.join(self.joints_dir, sport, vid_name + ".pkl")
            with open(joints_fp, "rb") as file :
                vid_joints = pickle.load(file)
        return vid_joints

    def get_player_joints(self, vid_joints, vid_len, player_id):

        # Pad with zeros for missing frames and missing players
        pad_joints = np.zeros((self.nb_joints, 2), dtype=np.float32)
        pad_scores = np.zeros((self.nb_joints,), dtype=np.float32) 
        
        player_joints = []
        player_scores = []
        
        frame_idx = 0
        while frame_idx < vid_len:
            if player_id in vid_joints[frame_idx].keys():
                frame_player_joints = vid_joints[frame_idx][player_id]
                if self.nb_joints == 17 and self.input_joints_type == "smpl":
                    frame_player_joints = from_smpl_to_coco(frame_player_joints)
                elif self.input_joints_type == "coco":
                    frame_player_joints = np.array(frame_player_joints[:self.nb_joints])                
                frame_player_scores = np.ones((self.nb_joints,), dtype=np.float32)
            else:
                frame_player_joints = pad_joints.copy()
                frame_player_scores = pad_scores.copy()
            if player_id in vid_joints[frame_idx].keys():
                frame_player_joints = vid_joints[frame_idx][player_id]
                if self.nb_joints == 17 and self.input_joints_type == "smpl":
                    frame_player_joints = from_smpl_to_coco(frame_player_joints)
                elif self.input_joints_type == "coco":
                    frame_player_joints = np.array(frame_player_joints[:self.nb_joints])
            
            player_joints.append(frame_player_joints)
            player_scores.append(frame_player_scores)
            frame_idx += 1
            
        return np.array(player_joints), np.array(player_scores)
    
    def add_gaussian_probs(self, player_vid_target_probas, event_frame, 
                       window_size, event_type, sigma=1.5):
        """
        Generates a Gaussian window centered on the event frame and adds it to the target probabilities.
        """
        if event_type == "jump" : dim = 0 # Hardcoded: To correct for other datasets
        elif event_type == "landing" : dim = 1
        else : raise ValueError("Type has to be 'jump' or 'landing'")
        center_frame = window_size // 2
        x = np.arange(window_size)
        gaussian_window = np.exp(-(x - center_frame)**2 / (2 * sigma**2))
        to_fill_idx_start = event_frame - window_size // 2
        to_fill_idx_last = event_frame + window_size // 2
        to_fill_idxs = np.arange(to_fill_idx_start, to_fill_idx_last + 1)
        for i, idx in enumerate(to_fill_idxs) :
            if idx < 0 or idx >= player_vid_target_probas.shape[0] : continue
            player_vid_target_probas[idx][dim] += gaussian_window[i]

        return player_vid_target_probas