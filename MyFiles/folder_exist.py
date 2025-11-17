import pickle

# Path to your pkl file
pkl_path = r"C:\Users\FarehaIllyas\Desktop\finalized_data\allFrames.pkl"

# Folder ID to check (as string)
target_id = '14'
# Load PKL fe
with open(pkl_path, "rb") as f:
    data = pickle.load(f)

found = False

for entry in data:
    # Only check valid tuples with 4 elements
    if isinstance(entry, tuple) or isinstance(entry , list) and len(entry) == 4:
        clip_id, start, end, label = entry
        if str(int(clip_id)) == str(int(target_id)):

            print(f"✅ Found: {entry}")
            found = True
print(len(data))
if not found:
    print(f"❌ Folder ID '{target_id}' not found in PKL file.")


with open(r'C:\Users\FarehaIllyas\Desktop\finalized_data\allFrames.pkl' , 'rb') as file:
    data = pickle.load(file)
 
# print()
c=0
p=0
z=0
for i in data:
    
    if isinstance(i, tuple ) or isinstance(i , list) and len(i) == 4:
        clip_id, start, end, label = i
        if i[0] == '14':
            print ("hh"  ,i )
        if i[-1] == 1:
            c+=1
        if str(int(clip_id)) == str(int(target_id)):
            print(i)
        elif i[-1] > 1:
            p+=1
        else:
            z+=1
 
print(len(data) , c ,p ,z)