import pickle
with open(r"C:\Users\FarehaIllyas\Desktop\AlphaPose_preproces\output\label_reduced_train_shuffled.pkl", 'rb') as f:
    sample_name, labels = pickle.load(f)

print("Unique labels in training:", sorted(set(labels)))
print("First 20 labels:", labels[:20])
