import numpy as np

# data_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\infrence\testing_keypoints\test_data.npy"
# data_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\fall_detection_infrence\test_fall_data.npy"
# output_data_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\fall_detection_infrence\test_fall_data_reduced.npy"

data_path = r"c:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\data.npy"
output_data_path = r"c:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\data_reduced.npy"

# Load data
data = np.load(data_path)
print("Original shape:", data.shape)

# Remove eyes and ears → keep 13 joints
keep_joints = [0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
data_reduced = data[:, :, :, keep_joints, :]

# Save reduced data
np.save(output_data_path, data_reduced)
print("Reduced shape:", data_reduced.shape)
print(f"✅ Saved reduced dataset to: {output_data_path}")
