import matplotlib.pyplot as plt

# 13 keypoints (same order as your dataset)
keypoints_labels = [
    "Nose", "LShoulder", "RShoulder", "LElbow", "RElbow",
    "LWrist", "RWrist", "LHip", "RHip", "LKnee",
    "RKnee", "LAnkle", "RAnkle"
]

# Dummy coordinates (you can replace with real ones from your .npy later)
# shape = (13, 2)  -> (x, y)
coords = [
    (0, 5),  # Nose
    (-1, 4), # LShoulder
    (1, 4),  # RShoulder
    (-1.5, 3), # LElbow
    (1.5, 3),  # RElbow
    (-2, 2),   # LWrist
    (2, 2),    # RWrist
    (-1, 2),   # LHip
    (1, 2),    # RHip
    (-1, 1),   # LKnee
    (1, 1),    # RKnee
    (-1, 0),   # LAnkle
    (1, 0),    # RAnkle
]

# Define skeleton edges (same as your layout)
edges = [
    (0, 1), (0, 2),
    (1, 3), (3, 5),
    (2, 4), (4, 6),
    (1, 7), (2, 8),
    (7, 9), (9, 11),
    (8, 10), (10, 12),
    (7, 8)
]

# Center node (Right Hip)
center = 8

# Plot
plt.figure(figsize=(5, 7))
for (i, j) in edges:
    x1, y1 = coords[i]
    x2, y2 = coords[j]
    plt.plot([x1, x2], [y1, y2], 'k-', lw=2)

# Plot keypoints
for i, (x, y) in enumerate(coords):
    color = 'red' if i == center else 'blue'
    plt.scatter(x, y, c=color, s=60)
    plt.text(x + 0.05, y + 0.05, keypoints_labels[i], fontsize=9)

# plt.gca().invert_yaxis()  # To match image coordinate system
plt.axis('equal')
plt.title("AlphaPose 13-Keypoint Skeleton (Center: Right Hip)")
plt.show()
