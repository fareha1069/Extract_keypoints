import os
import json

# format a
# json_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\keypoints_raw_1\fall_keypoints\1089\alphapose-results.json"
# json_path =  r"C:\Users\FarehaIllyas\Desktop\infrence_fall_detection\not_fall_keypoints\8\alphapose-results.json"
json_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\labelled_data\keypoints_raw_1\not_fall_keypoints\8\alphapose-results.json"
data = json.load(open(json_path))
print(data)