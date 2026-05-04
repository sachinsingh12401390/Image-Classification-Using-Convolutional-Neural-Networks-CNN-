from PIL import Image
import os

dataset_path = "Dataset"

for folder in os.listdir(dataset_path):
    folder_path = os.path.join(dataset_path, folder)
    
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        
        try:
            img = Image.open(file_path).convert("RGB")
            img.save(file_path, "JPEG")  # overwrite clean image
        except:
            print("Deleting bad file:", file_path)
            os.remove(file_path)

print("All images fixed successfully")