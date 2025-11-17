import os
import json
import shutil

# input_root = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\keypoints_raw_1\fall_keypoints"
# output_root = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\keypoints_raw_1\drop_fall_keypoints"

bad_folders = [] 
input_root = r"C:\Users\FarehaIllyas\Desktop\infrence_fall_detection\not_fall_keypoints"
output_root = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\keypoints_raw_1\drop_not_fall_keypoints"

log_file = os.path.join(input_root, "folders_with_bad_frames.txt")

ans = 0
ok_frames = 0
multi_perons_all = []
json_bad_format = 0
# Create destination folder if not exists
os.makedirs(output_root, exist_ok=True)

for folder in os.listdir(input_root):
    folder_path = os.path.join(input_root, folder)
    json_path = os.path.join(folder_path, "alphapose-results.json")
    vis_path = os.path.join(folder_path, "vis")
    
    if not os.path.isfile(json_path) or not os.path.isdir(vis_path):
        continue  # skip if JSON not found
    try:

        if os.path.getsize(json_path) == 0:
            print(f"⚠️ Skipping {folder} — empty alphapose-results.json")
            print(folder)
            json_bad_format =  json_bad_format + 1
            continue

        with open(json_path, "r") as f:
            data = json.load(f)

        if not isinstance(data, list):
            print(f"⚠️ Skipping {folder} — unexpected JSON format")
            print(folder)
            json_bad_format = json_bad_format + 1
            continue

    except json.JSONDecodeError:
        print(f"⚠️ Skipping {folder} — invalid JSON format")
        continue

    with open(json_path, "r") as f:
        data = json.load(f)
    
    person_count = {}
    for entry in data:
        img_id = entry["image_id"]
        person_count[img_id] = person_count.get(img_id, 0) + 1
    
#     bad_frames = {img_id for img_id, count in person_count.items() if count > 1}
#     if not bad_frames:
#         print(f"✅ Folder {folder}: no multi-person frames found")
#         continue
#     bad_folders.append(folder)

#     fazool_dir = os.path.join(vis_path, "fazool")
#     os.makedirs(fazool_dir, exist_ok=True)
    
#     for img_id in bad_frames:
#         # Typical naming: image_id + ".jpg" (adjust if PNG)
#         img_name = img_id
#         src_img = os.path.join(vis_path, img_name)
#         dst_img = os.path.join(fazool_dir, img_name)
#         if os.path.exists(src_img):
#             shutil.move(src_img, dst_img)


#     new_data = [entry for entry in data if entry.get("image_id") not in bad_frames]

#     # Save updated JSON
#     with open(json_path, "w") as f:
#         json.dump(new_data, f, indent=2)
#         # json.dump(new_data, f, separators=(",", ":"))

#     print(f"🧹 Cleaned {folder}: moved {len(bad_frames)} bad frame(s) → fazool/, updated JSON.")    

# if bad_folders:
#     with open(log_file, "w") as f:
#         for name in bad_folders:
#             f.write(name + "\n")
#     print(f"\n📄 Logged {len(bad_folders)} folder(s) with bad frames to:\n{log_file}")
# else:
#     print("\n✅ No folders contained multi-person frames.")
# print(len(bad_folders))    

    multi_frames = sum(1 for count in person_count.values() if count > 1)
    total = len(person_count)
    
    if total == 0:
        continue  # skip empty folders
    # if multi_frames>0 :
    ans+=multi_frames
    if multi_frames >= total / 2:
        # Move folder to drop_fall_keypoints
        dest_path = os.path.join(output_root, folder)
        shutil.move(folder_path, dest_path)
        ans += 1
    else:
        ok_frames += 1
        # print(f"✅ Folder {folder}: {multi_frames} multi-person frames out of {total}")
   
    multi_perons_all.append(multi_frames)
        
print(f"\n📦 Moved {ans} folder(s) (multi_frames >= total/2)")
print(f"✅ Remaining {ok_frames} folder(s) with mostly single person")
# multi_perons_all = sorted(multi_perons_all)
