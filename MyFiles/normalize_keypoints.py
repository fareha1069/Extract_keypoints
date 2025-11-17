import os
import json
import cv2
import pickle
import random

# === Paths ===
base_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\output\Walking_keypoints\video_0"
json_path = os.path.join(base_path, "alphapose-results.json")
frames_path = os.path.join(base_path, "vis")
output_pkl = os.path.join(base_path, "normalized_centered_keypoints.pkl")

# === Step 1: Get width and height from any frame ===
sample_frame = sorted(os.listdir(frames_path))[0]
img = cv2.imread(os.path.join(frames_path, sample_frame))
H, W, _ = img.shape
print(f"Frame size: {W}x{H}")

# === Step 2: Load JSON keypoints ===
with open(json_path, 'r') as f:
    data = json.load(f)

# === COCO keypoint indices for hips ===
LHip_idx = 11
RHip_idx = 12

# === Step 3: Normalize and center keypoints ===
all_frames = []
for frame in data:
    keypoints = frame['keypoints']
    x = keypoints[0::3]
    y = keypoints[1::3]
    s = keypoints[2::3]

    # Normalize
    x_norm = [val / W for val in x]
    y_norm = [val / H for val in y]

    # Compute center (mid-hip)
    if s[LHip_idx] > 0 and s[RHip_idx] > 0:
        x_center = (x_norm[LHip_idx] + x_norm[RHip_idx]) / 2
        y_center = (y_norm[LHip_idx] + y_norm[RHip_idx]) / 2
    else:
        # fallback: mean of visible joints
        visible_x = [x_norm[i] for i in range(len(s)) if s[i] > 0]
        visible_y = [y_norm[i] for i in range(len(s)) if s[i] > 0]
        x_center = sum(visible_x) / len(visible_x) if visible_x else 0
        y_center = sum(visible_y) / len(visible_y) if visible_y else 0

    # Center skeleton
    centered_frame = [[x_norm[i] - x_center, y_norm[i] - y_center, s[i]] for i in range(len(x))]
    all_frames.append(centered_frame)

# === Step 4: Adjust frame count to 35 ===
target_frames = 35
n = len(all_frames)

if n < target_frames:
    # evenly repeat random frames until 35
    diff = target_frames - n
    for _ in range(diff):
        insert_pos = random.randint(1, len(all_frames)-1)
        frame_to_repeat = all_frames[insert_pos-1]
        print(f"repeated frames : {insert_pos}")
        all_frames.insert(insert_pos, frame_to_repeat)
elif n > target_frames:
    # evenly sample 35 frames
    step = n / target_frames
    all_frames = [all_frames[int(i * step)] for i in range(target_frames)]

print(f"Adjusted frame count: {len(all_frames)} (originally {n})")

# === Step 5: Save as .pkl ===
with open(output_pkl, 'wb') as f:
    pickle.dump(all_frames, f)

print(f"\n✅ Normalized, Centered, and Frame-adjusted keypoints saved to: {output_pkl}")
print(f"Total frames processed: {len(all_frames)}")
print(f"Each frame shape: {len(all_frames[0])} joints × 3 (x, y, s)")
