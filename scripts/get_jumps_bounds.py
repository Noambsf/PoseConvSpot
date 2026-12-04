import json
import argparse
from pathlib import Path


def convert_events_to_intervals(new_events_data):
    """
    Converts a list of video event predictions into interval pairs per player ID.
    
    Input format:
        [{"video": "inference/video/1", "events": [{"frame": 76, "label": "jump"}, ...]}, ...]
        
    Output format:
        {"1": [], "2": [[132, 145], [221, 233]], ...}
    """
    converted_jumps = {}

    for entry in new_events_data:
        # Extract player ID from video string (e.g., "inference/video/2" -> "2")
        video_str = entry.get("video", "")
        player_id = str(video_str.split("/")[-1])

        events = entry.get("events", [])

        # Sort events chronologically by frame index
        sorted_events = sorted(events, key=lambda x: x["frame"])

        jump_intervals = []
        current_jump_start = None

        for event in sorted_events:
            label = event.get("label")
            frame = event.get("frame")

            if label == "jump":
                current_jump_start = frame
            elif label == "landing" and current_jump_start is not None:
                if frame > current_jump_start:
                    jump_intervals.append([current_jump_start, frame])
                    current_jump_start = None

        converted_jumps[player_id] = jump_intervals

    return converted_jumps


def convert_jump_json_file(input_path, output_path):
    """
    Reads the new JSON format file and writes the converted old format JSON.
    """
    with open(input_path, "r") as f:
        new_data = json.load(f)

    converted_data = convert_events_to_intervals(new_data)

    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(converted_data, f, indent=2)

    print(f"Successfully converted jump predictions to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert new jump events JSON to legacy interval format.")
    parser.add_argument("--input_json", required=True, help="Path to new event-based predictions JSON file")
    parser.add_argument("--output_json", required=True, help="Path to save converted legacy interval JSON file")

    args = parser.parse_args()
    convert_jump_json_file(args.input_json, args.output_json)