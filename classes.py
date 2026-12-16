import os
from pathlib import Path
from collections import defaultdict

# Set folder path
cwd = os.getcwd()
folder1 = os.path.join(cwd, 'Road Damage Images')

# Dictionary to store file info by type
file_info = defaultdict(list)

# Walk through the folder recursively
for root, dirs, files in os.walk(folder1):
    for file in files:
        file_path = os.path.join(root, file)
        ext = Path(file).suffix.lower()
        file_info[ext].append(file_path)

# Summary
total_files = sum(len(v) for v in file_info.values())
print(f"Exploring Folder 1 recursively: {folder1}")
print(f"Total files found: {total_files}")
print("File types and counts:")
for ext, files in file_info.items():
    print(f"  {ext if ext else 'No Extension'} : {len(files)} files")

# Optional: show first 10 files of each type
print("\nSample files by type:")
for ext, files in file_info.items():
    print(f"\nExtension: {ext if ext else 'No Extension'}")
    for f in files[:10]:
        print(f"  {f}")

# Optional: separate images
image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
image_paths = []
for ext in image_extensions:
    image_paths.extend(file_info.get(ext, []))

print(f"\nTotal images found: {len(image_paths)}")
print("First 10 images:")
print(image_paths[:10])
import os

labels_folder = os.path.join(os.getcwd(), 'Road Damage Images', 'labels')
classes = set()

# Read all label files and extract classes
for label_file in os.listdir(labels_folder):
    path = os.path.join(labels_folder, label_file)
    with open(path, 'r') as f:
        for line in f:
            # assuming each line: class_id x y w h (YOLO-style)
            cls = line.split()[0]  # first value is class
            classes.add(cls)

print("Detected classes:", sorted(classes))
