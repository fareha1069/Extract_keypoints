import numpy as np

# Path to your saved numpy file
# data_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\output\data_reduced.npy"
data_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\fall_detection_infrence\test_fall_data.npy"
# Load the file
data = np.load(data_path)

# Print shape and verify
print("✅ Data loaded successfully!")
print("Shape:", data.shape)  # Expected: (N, 3, 35, 17, 1)
