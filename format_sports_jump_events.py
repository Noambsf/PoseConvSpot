# Format SportsJumpMotion annotations to the E2E-like format

import os
import os.path as osp
import json
from tqdm import tqdm

sportsjump_root = "/mnt/hdd2/noam/SportsJumpMotion"

for split in ["test", "train", "validation"] :
    e2e_split_annotations = []
    for sport in ["Basketball", "Volleyball"] : 
        players_images_fp = f"{sportsjump_root}/{split}/images/{sport}"
        event_annotations_fp = f"{sportsjump_root}/{split}/event_annotations/{sport}"
        videos_names = os.listdir(players_images_fp)

        for video_name in tqdm(videos_names) :
            video_imgs_fp = osp.join(players_images_fp, video_name)
            video_event_annotations_fp = osp.join(event_annotations_fp, f"{video_name}.json")

            with open(video_event_annotations_fp, "r") as file :
                video_event_annotations = json.load(file)
            fps = video_event_annotations["fps"]

            for player_id in os.listdir(video_imgs_fp) :
                player_path = osp.join(video_imgs_fp, player_id)

                player_formatted_events = []
                for players_events in video_event_annotations["events"] :
                    if str(players_events["player_id"]) == player_id :
                        for jump in players_events["jump_sequences"] :
                            
                            # Jump
                            j_frame = jump["jumping_frame"]
                            if j_frame != -1 :
                                player_formatted_events.append({
                                    "frame": j_frame, 
                                    "label": "jump"
                                })

                            # Landing
                            l_frame = jump["landing_frame"]
                            if l_frame != -1 : 
                                player_formatted_events.append({
                                    "frame": l_frame,  
                                    "label": "landing"
                                })
                
                if not player_formatted_events: continue

                video_name_e2e = f"{split}/images/{sport}/{video_name}/{player_id}"
                player_video_annotation = {
                    "video": video_name_e2e, 
                    "fps": fps, 
                    "events": player_formatted_events,
                }
                e2e_split_annotations.append(player_video_annotation)

    if split == "validation" : split = "val"
    with open(f"data/sports_jump/{split}.json", "w") as file :
        json.dump(e2e_split_annotations, file, indent=4)    
            