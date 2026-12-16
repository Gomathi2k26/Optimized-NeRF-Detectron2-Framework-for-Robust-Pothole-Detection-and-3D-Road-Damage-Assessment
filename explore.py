import os
import pandas as pd

# Current working directory
cwd = os.getcwd()

# Folder paths
folder1 = os.path.join(cwd, 'Road Damage Images')
folder2 = os.path.join(cwd, 'Environmental Factors')

# -----------------------------
# Explore Folder 1 recursively
# -----------------------------
print(f"Exploring Folder 1 recursively: {folder1}")
image_extensions = ('.png', '.jpg', '.jpeg')
all_images = []

for root, dirs, files in os.walk(folder1):
    images = [os.path.join(root, f) for f in files if f.lower().endswith(image_extensions)]
    all_images.extend(images)

print(f"Total images found: {len(all_images)}")
print("First 10 images:", all_images[:10])

# -----------------------------
# Explore Folder 2 (CSV files)
# -----------------------------
print(f"\nExploring Folder 2: {folder2}")
files2 = os.listdir(folder2)
csv_files = [f for f in files2 if f.lower().endswith('.csv')]
env_data = {}

for csv in csv_files:
    path = os.path.join(folder2, csv)
    df = pd.read_csv(path)
    env_data[csv] = df
    print(f"\nFile: {csv}, Shape: {df.shape}")
    print(df.head(3))

from PIL import Image

# Example: read and resize first image
img_path = all_images[0]
img = Image.open(img_path).convert('RGB')
img = img.resize((224, 224))  # typical ViT input
img.show()  # preview
