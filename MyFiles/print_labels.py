import pickle
import matplotlib.pyplot as plt
import numpy as np
# Path to your normalized keypoints file
# pkl_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\fall_detection_infrence\test_fall_reduced_label.pkl"
# pkl_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\test_fall_frame_indices.pkl"\

# pkl_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\frame_data\allFrames.pkl"
# pkl_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\all_folders.pkl"
# pkl_path = r"C:\Users\FarehaIllyas\Desktop\Pose_Based_Fall_Detection\st_gcn\data\data_reduced_train_shuffled.npy"

pkl_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\final_train_label.pkl"
# Load keypoints
with open(pkl_path, 'rb') as f:
    data = pickle.load(f)
# print(f"shape {data.shape}" )
print(f"Total frames: {len(data)}")
print(f"Joints per frame: {data[0][463]}")
print(f"Joints per frame: {data[1][463]}")

# print(f"Values per joint: {data[1][6]} (x, y, s)\n")

numpy_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\final_train_data.npy"
data = np.load(numpy_path)
print(data.shape)