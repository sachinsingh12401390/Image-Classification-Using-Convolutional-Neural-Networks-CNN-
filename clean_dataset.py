from PIL import Image
import os

dataset_path = "Dataset"

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)
    
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        
        try:
            img = Image.open(file_path)
            img.verify()
        except:
            print("Deleting corrupted file:", file_path)
            os.remove(file_path)

print("Dataset cleaned successfully")