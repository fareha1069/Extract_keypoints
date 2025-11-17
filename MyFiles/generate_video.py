import os
import cv2
import pickle
import numpy as np

# === Paths ===
base_root = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\fall_detection_infrence"
output_video_dir = os.path.join(base_root, "labeled_videos")
os.makedirs(output_video_dir, exist_ok=True)

# === Load data ===
with open("test_fall_frame_indices.pkl", "rb") as f:
    all_frame_indices = pickle.load(f)  # (30, 35)

with open("test_fall_label.pkl", "rb") as f:
    sample_names, true_labels = pickle.load(f)

predictions = np.load("predictions.npy")  # shape (30,)

map_inv = {v:k for k,v in {"walking" : 0 , "sitting" :1 , "standing" : 2 , "sitdown": 3 , "standup" : 4 , "lying" : 5 , "fall" : 6}.items()}

# === Generate videos ===
for idx, sample_name in enumerate(sample_names):
    activity, video_folder = sample_name.split("_", 1)
    vis_folder = os.path.join(base_root, activity, video_folder, "vis")
    
    if not os.path.exists(vis_folder):
        print(f"⚠️ Missing folder: {vis_folder}")
        continue

    # Load frame indices
    frame_indices = all_frame_indices[idx]
    frame_files = sorted(os.listdir(vis_folder))
    
    # Video writer
    sample_frame = cv2.imread(os.path.join(vis_folder, frame_files[0]))
    H, W, _ = sample_frame.shape
    out_path = os.path.join(output_video_dir, f"{sample_name}_pred.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, 10, (W, H))  # 10 fps
    
    pred_label = map_inv[predictions[idx]]  # get predicted activity name
    
    for i in frame_indices:
        frame_path = os.path.join(vis_folder, frame_files[i])
        img = cv2.imread(frame_path)
        cv2.putText(img, f"Pred: {pred_label}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
        out.write(img)
    
    out.release()
    print(f"Saved labeled video: {out_path}")

print("✅ All videos saved with predicted labels.")
