import os
import os.path as osp
import json
import cv2
import argparse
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

def load_tracking_data(tracking_path):
    tracks = defaultdict(list)
    with open(tracking_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            frame = int(float(parts[0]))
            player_id = int(float(parts[1]))
            x = float(parts[2])
            y = float(parts[3])
            w = float(parts[4])
            h = float(parts[5])
            
            tracks[frame].append({
                'id': player_id,
                'bbox': (int(x), int(y), int(w), int(h))
            })
    return tracks

def is_jumping(player_id, frame_idx, intervals):
    if player_id not in intervals:
        return False
    for start, end in intervals[player_id]:
        if start <= frame_idx <= end:
            return True
    return False

def main():
    parser = argparse.ArgumentParser(description="Visualize player jump data on video.")
    parser.add_argument("--video_fp", required=True, help="Path to the original MP4 video")
    parser.add_argument("--pred_events_fp", required=True, help="Path to the inference results JSON file")
    parser.add_argument("--tracking_fp", required=True, help="Path to the frameTracks.txt file")
    parser.add_argument("--output_fp", default="output_visualization.mp4", help="Path for the output video")
    args = parser.parse_args()

    print("Loading data...")
    intervals = load_jump_intervals(args.pred_events_fp)
    tracks = load_tracking_data(args.tracking_fp)
    os.makedirs(osp.dirname(args.output_fp), exist_ok=True)

    # Open video reader via OpenCV
    cap = cv2.VideoCapture(args.video_fp)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video: {args.video_fp}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    # ImageIO Writer Setup
    print("Initializing imageio video writer...")
    writer = imageio.get_writer(args.output_fp, fps=fps, codec='libx264')

    print("Generating video visualization...")
    frame_idx = 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in tracks:
            for track in tracks[frame_idx]:
                p_id = track['id']
                x, y, w, h = track['bbox']
                
                if is_jumping(p_id, frame_idx, intervals):
                    color = (0, 0, 255)  # OpenCV BGR Red
                    status_txt = "JUMP"
                else:
                    color = (0, 255, 0)  # OpenCV BGR Green
                    status_txt = "GROUND"

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                label = f"ID:{p_id} ({status_txt})"
                cv2.putText(frame, label, (x, max(15, y - 5)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        writer.append_data(frame_rgb)
        frame_idx += 1

    cap.release()
    writer.close()
    print(f"[SUCCESS] Video saved to: {args.output_fp}")

if __name__ == "__main__":
    main()