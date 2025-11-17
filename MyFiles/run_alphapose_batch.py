import os
import subprocess

# Paths
input_root = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data"
output_root = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\fall_keypoints_raw"

# input_root = r"C:\Users\FarehaIllyas\Downloads"
# output_root = r"C:\Users\FarehaIllyas\Downloads"

# Activity folders
activities = [ "fall_2"]

# Config + Checkpoint paths
cfg_path = r"configs/coco/resnet/256x192_res50_lr1e-3_1x.yaml"
ckpt_path = r"AlphaPose/pretrained_models/fast_res50_256x192.pth"

# Use your venv Python path
python_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\alphapose-env\Scripts\python.exe"

for activity in activities:
    input_activity_path = os.path.join(input_root, activity)
    output_activity_path = os.path.join(output_root, f"{activity}_keypoints")
    os.makedirs(output_activity_path, exist_ok=True)

    for subfolder in os.listdir(input_activity_path):
        subfolder_path = os.path.join(input_activity_path, subfolder)
        if not os.path.isdir(subfolder_path):
            continue  # skip if not a folder

        print(f"Processing frames from: {subfolder_path}")

        output_folder = os.path.join(output_activity_path, subfolder)
        if os.path.exists(output_folder) and os.listdir(output_folder):
            print(f"⚠️ Skipping {subfolder} — already processed.")
            continue
        os.makedirs(output_folder, exist_ok=True)

        # Full AlphaPose command
        cmd = [
            python_path,
            r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\AlphaPose\scripts\demo_inference.py",
            "--cfg", cfg_path,
            "--checkpoint", ckpt_path,
            "--detector", "yolo",
            "--indir", subfolder_path,
            "--outdir", output_folder,
            "--save_img"
        ]

        subprocess.run(cmd)
