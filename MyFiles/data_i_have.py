import os
import pickle

# Base path jahan 'fall' aur 'not_fall' folders hain
base_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data"

all_folders = []

# Loop over main folders
for category in ['fall', 'not_fall']:
    category_path = os.path.join(base_path, category)
    if os.path.exists(category_path):
        # Get all subfolders and add to list
        subfolders = [name for name in os.listdir(category_path) if os.path.isdir(os.path.join(category_path, name))]
        all_folders.extend(subfolders)

# Save to pickle file
with open("all_folders.pkl", "wb") as f:
    pickle.dump(all_folders, f)

print(f"Total folders saved: {len(all_folders)}")
