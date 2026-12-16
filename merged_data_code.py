import os
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# ==========================
# 1. Load Images & Timestamps (relative paths from 'Road Damage Images')
# ==========================
base_folder = os.path.join(os.getcwd(), "Road Damage Images")
image_folder = os.path.join(base_folder, "images")
label_folder = os.path.join(base_folder, "labels")

image_files = [os.path.join(image_folder, f) for f in os.listdir(image_folder)
               if f.lower().endswith(('.jpg', '.png'))]

timestamps = []
relative_paths = []

for f in image_files:
    base = os.path.basename(f)
    try:
        ts = datetime.strptime(base.split('.')[0], "%Y%m%d_%H%M%S")
    except:
        ts = pd.NaT
    timestamps.append(ts)

    # Relative path from base_folder
    rel_path = os.path.relpath(f, start=os.getcwd())  # keeps "Road Damage Images\images\..."
    relative_paths.append(rel_path)

df_images = pd.DataFrame({
    'image_path': relative_paths,
    'timestamp': timestamps
})
df_images['date'] = df_images['timestamp'].dt.date

# ==========================
# 2. Read class labels from YOLO-style txt files
# ==========================
classes = []
image_class_map = []

for img_path in relative_paths:
    base = Path(img_path).stem
    label_file = os.path.join(label_folder, f"{base}.txt")
    if os.path.exists(label_file):
        with open(label_file, 'r') as f:
            lines = f.readlines()
            if lines:
                cls = lines[0].split()[0]
            else:
                cls = '0'
    else:
        cls = '0'
    image_class_map.append(int(cls))
    if cls not in classes:
        classes.append(cls)

df_images['class'] = image_class_map
print("Detected classes:", sorted(classes))

# ==========================
# 3. Prepare Environmental Data (Simulated)
# ==========================
unique_dates = df_images['date'].unique()
np.random.seed(42)

df_env = pd.DataFrame({
    'date': unique_dates,
    'AverageTemperature': np.random.uniform(15, 35, size=len(unique_dates)),
    'Precipitation': np.random.uniform(0, 20, size=len(unique_dates)),
    'FreezeThawCycles': np.random.randint(0, 5, size=len(unique_dates)),
    'Humidity': np.random.uniform(30, 90, size=len(unique_dates)),
    'WindSpeed': np.random.uniform(0, 15, size=len(unique_dates)),
    'SolarRadiation': np.random.uniform(100, 1000, size=len(unique_dates)),
    'Latitude': ['10.33N'] * len(unique_dates),
    'Longitude': ['10.33E'] * len(unique_dates)
})
df_env.interpolate(method='linear', inplace=True)

# ==========================
# 4. Merge Images with Environmental Data
# ==========================
df_merged = pd.merge(df_images, df_env, on='date', how='left')

# ==========================
# 5. Add DamageScore (simulated target)
# ==========================
if 'DamageScore' not in df_merged.columns:
    np.random.seed(42)
    df_merged['DamageScore'] = np.random.uniform(0, 1, size=len(df_merged))

# ==========================
# 6. Standardize Environmental Features
# ==========================
env_features = ['AverageTemperature', 'Precipitation', 'FreezeThawCycles',
                'Humidity', 'WindSpeed', 'SolarRadiation']
scaler = StandardScaler()
df_merged[env_features] = scaler.fit_transform(df_merged[env_features])

# ==========================
# 7. Save final dataset
# ==========================
output_file = "merged_dataset_with_classes.csv"
df_merged.to_csv(output_file, index=False)
print(f"Merged dataset saved to: {output_file}")


# ==========================
# 8. PyTorch Dataset Class
# ==========================
class RoadDamageDataset(Dataset):
    def __init__(self, df, img_size=224, transform=None, base_folder=None):
        self.df = df
        self.img_size = img_size
        self.transform = transform or transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor()
        ])
        self.base_folder = base_folder or ""
        self.env_features = ['AverageTemperature', 'Precipitation', 'FreezeThawCycles',
                             'Humidity', 'WindSpeed', 'SolarRadiation']

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Load image using relative path
        img_path = os.path.join(self.base_folder, row['image_path'])
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        env = torch.tensor(row[self.env_features].astype(np.float32).values, dtype=torch.float32)
        target = torch.tensor(float(row['DamageScore']), dtype=torch.float32)
        cls = torch.tensor(int(row['class']), dtype=torch.long)
        return img, env, target, cls


# ==========================
# 9. DataLoader
# ==========================
dataset = RoadDamageDataset(df_merged, base_folder=os.getcwd())
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# Check one batch
for imgs, envs, targets, cls in loader:
    print("Images:", imgs.shape)
    print("Environmental features:", envs.shape)
    print("Targets:", targets.shape)
    print("Classes:", cls.shape)
    break
