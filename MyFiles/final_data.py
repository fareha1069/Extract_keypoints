import os
import json
import cv2
import pickle
import numpy as np
import random

# === Paths ===
# base_root = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\output"
# base_root = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\fall_detection_infrence"
base_root = r"C:\Users\FarehaIllyas\Desktop"
# activities = ["Walking_keypoints" , "Sitting_keypoints" , "Standing_keypoints", "Sit down_keypoints" ,"Stand up_keypoints" , "Lying down_keypoints", "Fall down_keypoints"]

# activities = ["walking" , "sitting" ,"standing" , "sitdown" , "standup" , "lying" , "fall"]
fall = os.path.join(base_root, r"finalized_data\labelled_data\keypoints_raw_1\fall_keypoints")
not_fall = os.path.join(base_root, r"infrence_fall_detection\not_fall_keypoints")

activities = [ fall , not_fall ]
output_data_npy = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\data.npy"
output_label_pkl = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\label.pkl"

# map = {"walking" : 0 , "sitting" :1 , "standing" : 2 , "sitdown": 3 , "standup" : 4 , "lying" : 5 , "fall" : 6}
# map = {"fall" : 1 , "not fall" : 0}

map_labels = {
    "fall_keypoints": 1,
    "not_fall_keypoints": 0
}
actual_count = 0 
target_frames = 35
num_joints = 17
C, M = 3, 1  # (x, y, confidence), single person
zero_count = 0
count =  0
samples = 0 
all_samples = []
sample_names = []
all_labels = []
all_frame_indices = []  # to store used frame numbers for each sample

for label_idx, activity in enumerate(activities):
    activity_path = activity
    print(activity)
    if not os.path.exists(activity_path):
        # print(f"⚠️ Skipping missing folder: {activity_path}")
        continue
    
    for video_folder in os.listdir(activity_path):
        
        video_path = os.path.join(activity_path, video_folder)
        print(video_path)
        if not os.path.isdir(video_path):
            continue
        actual_count = actual_count + 1
        json_path = os.path.join(video_path, "alphapose-results.json")
        frames_path = os.path.join(video_path, "vis")
        if not os.path.exists(json_path) or not os.path.exists(frames_path):
            zero_count = zero_count + 1
            continue
        # full_path = os.path.join(frames_path , "fazool")
        
        # if os.path.isdir(full_path):
        #     continue

        frames_list = [f for f in sorted(os.listdir(frames_path))
               if os.path.isfile(os.path.join(frames_path, f))]

        if not frames_list:
            print(f"⚠️ No valid frames found in {frames_path}")
            zero_count += 1
            continue
        # === Get frame size ===
        # sample_frame = sorted(os.listdir(frames_path))[0]
        # img = cv2.imread(os.path.join(frames_path, sample_frame))
        
        sample_frame = frames_list[0]
        img_path = os.path.join(frames_path, sample_frame)
        img = cv2.imread(img_path)

        if img is None:
            print(f"⚠️ Could not read {img_path}")
            zero_count += 1
            continue
        H, W, _ = img.shape

        # === Load keypoints ===
        with open(json_path, 'r') as f:
            data = json.load(f)

        LHip_idx, RHip_idx = 11, 12
        all_frames = []

        for frame in data:
            keypoints = frame['keypoints']
            x = keypoints[0::3]
            y = keypoints[1::3]
            s = keypoints[2::3]

            x_norm = [val / W for val in x]
            y_norm = [val / H for val in y]

            if s[LHip_idx] > 0 and s[RHip_idx] > 0:
                x_center = (x_norm[LHip_idx] + x_norm[RHip_idx]) / 2
                y_center = (y_norm[LHip_idx] + y_norm[RHip_idx]) / 2
            else:
                visible_x = [x_norm[i] for i in range(len(s)) if s[i] > 0]
                visible_y = [y_norm[i] for i in range(len(s)) if s[i] > 0]
                x_center = sum(visible_x) / len(visible_x) if visible_x else 0
                y_center = sum(visible_y) / len(visible_y) if visible_y else 0

            centered_frame = [[x_norm[i] - x_center, y_norm[i] - y_center, s[i]] for i in range(len(x))]
            all_frames.append(centered_frame)

        n = len(all_frames)
        if n == 0:
            zero_count = zero_count + 1
            # print("came")
            continue
        
        # frame_indices = list(range(n))  # original frame indics
        frame_ids = [os.path.basename(frame['image_id']) for frame in data]  # store image filenames

        # === Adjust frames to 35 ===
        if n < target_frames:
            if n <= 12:
                count = count + 1
                continue
                # print(f"only one frame in the clip ; {video_path}" )
            else:
                samples = samples+1
                diff = target_frames - n
                for _ in range(diff):
                    insert_pos = random.randint(1, len(all_frames)-1)
                    all_frames.insert(insert_pos, all_frames[insert_pos-1])
                    frame_ids.insert(insert_pos, frame_ids[insert_pos-1])  # duplicate corresponding filename

        elif n > target_frames:
            samples = samples + 1
            indices = np.linspace(0, n - 1, target_frames, dtype=int)
            all_frames = [all_frames[i] for i in indices]
            frame_ids = [frame_ids[i] for i in indices]
            # frame_indices = [frame_indices[i] for i in indices]
        else:
            samples = samples + 1 
        all_frame_indices.append(frame_ids)       

        # === Convert to ST-GCN format ===
        all_frames = np.array(all_frames)            # (T, V, C)
        sample = np.transpose(all_frames, (2, 0, 1)) # (C, T, V)
        sample = np.expand_dims(sample, axis=-1)     # (C, T, V, M)
        # if sample.shape == (3, target_frames, num_joints, 1):
        all_samples.append(sample)

        # all_labels.append(map[activity])
        folder_name = os.path.basename(activity)
        all_labels.append(map_labels.get(folder_name, -1))

        print(video_folder)
        sample_names.append(f"{activity}_{video_folder}")
        # else:
            # print(f"⚠️ Skipping invalid sample {activity}/{video_folder} with shape {sample.shape}")

        # print(f"✅ {activity}/{video_folder}  --> {sample.shape}")
print(f"zero count {zero_count}")
print(f"count : {count}")
print(f"samples: {samples}")
print(f"all folders count in both activities {actual_count}" )
# === Convert to numpy ===
all_samples = np.stack(all_samples)  # (N, C, T, V, M)

# === Save ===
np.save(output_data_npy, all_samples)

with open(output_label_pkl, 'wb') as f:
    pickle.dump((sample_names, all_labels), f)

print("\n🎯 Dataset ready!")
print(f"Total videos: {len(all_samples)}")
print(f"Data saved to: {output_data_npy}")
print(f"Labels saved to: {output_label_pkl}")

# with open("test_fall_frame_indices.pkl", "wb") as f:
#     pickle.dump(all_frame_indices, f)
# print("Frame indices saved to test_fall_frame_indices.pkl")
