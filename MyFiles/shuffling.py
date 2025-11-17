import numpy as np
import pickle

# === paths ===
# data_path = r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\output\data_reduced_train.npy"
# label_path =  r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\output\label_reduced_train.pkl"
data_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\data_reduced.npy"
label_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\label.pkl"

# === load files ===
data = np.load(data_path)  # shape (N, C, T, V, M)
with open(label_path, 'rb') as f:
    sample_name, labels = pickle.load(f)

# === check length consistency ===
assert len(labels) == len(data), "Data and labels count mismatch!"

# === generate and apply same shuffle ===
indices = np.arange(len(labels))
np.random.shuffle(indices)

data_shuffled = data[indices]
labels_shuffled = [labels[i] for i in indices]
sample_name_shuffled = [sample_name[i] for i in indices]

# === save shuffled versions ===
np.save(r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\data_reduced_shuffle.npy", data_shuffled)
with open(r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\label_shuffled.pkl", 'wb') as f:
    pickle.dump((sample_name_shuffled, labels_shuffled), f)

print("✅ Data and labels shuffled successfully!")
print("Old shape:", data.shape)
print("Shuffled data saved.")
