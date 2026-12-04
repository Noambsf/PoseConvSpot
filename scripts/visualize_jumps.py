import os
import os.path as osp
import json
import pickle
import cv2
import argparse
import numpy as np
import imageio # pip install --upgrade imageio imageio-ffmpeg
from collections import defaultdict


def load_jump_intervals(json_path):
    with open(json_path, 'r') as f:
        data = json.load(f)

    player_intervals = defaultdict(list)

    for item in data:
        video_str = item.get("video", "")
        if not video_str:
            continue
        try:
            player_id = int(video_str.split('/')[-1])
        except ValueError:
            continue

        events = item.get("events", [])
        jumps = sorted([e['frame'] for e in events if e['label'] == 'jump'])
        landings = sorted([e['frame'] for e in events if e['label'] == 'landing'])

        for j_frame in jumps:
            possible_landings = [l for l in landings if l >= j_frame]
            if possible_landings:
                l_frame = possible_landings[0]
                player_intervals[player_id].append((j_frame, l_frame))
                landings.remove(l_frame)
            else:
                player_intervals[player_id].append((j_frame, j_frame + 20))

    return player_intervals


def kpts_to_bbox(kpts, img_w, img_h, pad_ratio=0.08):
    """
    Convertit un tableau (17, 2) de keypoints COCO en bounding box (x, y, w, h)
    avec un léger padding. Retourne None si aucun keypoint valide n'est présent.
    """
    kpts = np.asarray(kpts, dtype=np.float32)
    if kpts.ndim != 2 or kpts.shape[0] == 0:
        return None

    # Filtre les points non détectés ((0, 0), hors image ou NaN/inf)
    valid = (
        np.isfinite(kpts[:, 0]) & np.isfinite(kpts[:, 1]) &
        ~((kpts[:, 0] == 0) & (kpts[:, 1] == 0)) &
        (kpts[:, 0] >= 0) & (kpts[:, 1] >= 0)
    )
    valid_kpts = kpts[valid]
    if len(valid_kpts) == 0:
        return None

    x_min, y_min = valid_kpts[:, 0].min(), valid_kpts[:, 1].min()
    x_max, y_max = valid_kpts[:, 0].max(), valid_kpts[:, 1].max()

    box_w = max(1.0, x_max - x_min)
    box_h = max(1.0, y_max - y_min)

    pad_x = box_w * pad_ratio
    pad_y = box_h * pad_ratio

    x1 = max(0, int(np.floor(x_min - pad_x)))
    y1 = max(0, int(np.floor(y_min - pad_y)))
    x2 = min(img_w - 1, int(np.ceil(x_max + pad_x)))
    y2 = min(img_h - 1, int(np.ceil(y_max + pad_y)))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2 - x1, y2 - y1


def is_jumping(player_id, frame_idx, intervals):
    if player_id not in intervals:
        return False
    for start, end in intervals[player_id]:
        if start <= frame_idx <= end:
            return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Visualize player jump data on video using 2D joints.")
    parser.add_argument("--video_fp", required=True, help="Path to the original MP4 video")
    parser.add_argument("--pred_events_fp", required=True, help="Path to the inference results JSON file")
    parser.add_argument("--joints_fp", required=True, help="Path to the joints PKL file")
    parser.add_argument("--output_fp", default="output_visualization.mp4", help="Path for the output video")
    parser.add_argument("--pad_ratio", type=float, default=0.08, help="Padding ratio around keypoint bounds")
    parser.add_argument("--draw_kpts", action="store_true", help="Optionally draw 2D keypoints inside bbox")
    args = parser.parse_args()

    print("Loading data...")
    intervals = load_jump_intervals(args.pred_events_fp)
    with open(args.joints_fp, "rb") as f:
        joints_data = pickle.load(f)

    out_dir = osp.dirname(args.output_fp)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(args.video_fp)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {args.video_fp}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or joints_data.get("fps", 30)
    img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print("Initializing imageio video writer...")
    writer = imageio.get_writer(args.output_fp, fps=fps, codec='libx264')

    print("Generating video visualization...")
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_players = joints_data.get(frame_idx, {})
        for p_id, kpts in frame_players.items():
            bbox = kpts_to_bbox(kpts, img_w, img_h, pad_ratio=args.pad_ratio)
            if bbox is None:
                continue

            x, y, w, h = bbox
            if is_jumping(p_id, frame_idx, intervals):
                color = (0, 0, 255)  # OpenCV BGR Red
                status_txt = "JUMP"
            else:
                color = (0, 255, 0)  # OpenCV BGR Green
                status_txt = "GROUND"

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            label = f"ID:{p_id} ({status_txt})"
            cv2.putText(
                frame, label, (x, max(15, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )

            if args.draw_kpts:
                for kx, ky in np.asarray(kpts):
                    if kx > 0 and ky > 0:
                        cv2.circle(frame, (int(kx), int(ky)), 2, color, -1)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        writer.append_data(frame_rgb)
        frame_idx += 1

    cap.release()
    writer.close()
    print(f" Video saved to: {args.output_fp}")


if __name__ == "__main__":
    main()