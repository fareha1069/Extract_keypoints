import os
import pickle
import shutil

# Paths
raw_frames_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\raw_frames_2"
output_base = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data"
pkl_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\allFrames.pkl"
processed_list = []

fall_output = os.path.join(output_base, "fall_2")
not_fall_output = os.path.join(output_base, "not_fall_2")
os.makedirs(fall_output, exist_ok=True)
os.makedirs(not_fall_output, exist_ok=True)

# Load PKL
with open(pkl_path, "rb") as f:
    data = pickle.load(f)

for entry in data:
    # Skip wrong formatted ones
    if len(entry) == 4:
        clip_id, start_frame, end_frame, label = entry
        clip_id = int(clip_id)
        print(clip_id)
        clip_folder = os.path.join(raw_frames_path, str(clip_id))

        if not os.path.exists(clip_folder):
            print(f"⚠️ Clip {clip_id} not found, skipping")
            continue

        dest_folder = fall_output if label == 1 else not_fall_output
        new_clip_folder = os.path.join(dest_folder, str(clip_id))
        os.makedirs(new_clip_folder, exist_ok=True)

        # Copy frames from start to end
        copied = 0
        for i in range(start_frame, end_frame + 1):
            frame_name = f"frame_{i:05d}.jpg"
            src_file = os.path.join(clip_folder, frame_name)
            if os.path.exists(src_file):
                shutil.copy2(src_file, os.path.join(new_clip_folder, frame_name))
                copied += 1

        if copied > 0:
            processed_list.append((clip_id, start_frame, end_frame, label))
            # ✅ Delete original folder to free space
            shutil.rmtree(clip_folder)
            print(f"✅ Copied and deleted clip {clip_id} ({copied} frames)")

# Save processed list
processed_pkl_path = os.path.join(output_base, "processed_clips.pkl")
with open(processed_pkl_path, "wb") as f:
    pickle.dump(processed_list, f)

print("🎉 All clips processed and saved.")
