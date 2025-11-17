import numpy as np
import pickle
from sklearn.model_selection import train_test_split

# === Paths ===
data_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\final_data_reduced_shuffled.npy"
label_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\final_label_shuffled.pkl"

# Output paths
train_data_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\final_train_data.npy"
test_data_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\final_test_data.npy"
train_label_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\final_train_label.pkl"
test_label_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\processed_data\final_test_label.pkl"

# === Load data ===
X = np.load(data_path)  # shape: (N, C, T, V, M)
with open(label_path, 'rb') as f:
    sample_names, y = pickle.load(f)

# === Split data (e.g., 80% train, 20% test) ===
X_train, X_test, y_train, y_test, names_train, names_test = train_test_split(
    X, y, sample_names, test_size=0.2, random_state=42, shuffle=True
)

# === Save train/test splits ===
np.save(train_data_path, X_train)
np.save(test_data_path, X_test)

with open(train_label_path, 'wb') as f:
    pickle.dump((names_train, y_train), f)

with open(test_label_path, 'wb') as f:
    pickle.dump((names_test, y_test), f)

print("✅ Train/Test split done!")
print(f"Train samples: {len(X_train)}, Test samples: {len(X_test)}")
