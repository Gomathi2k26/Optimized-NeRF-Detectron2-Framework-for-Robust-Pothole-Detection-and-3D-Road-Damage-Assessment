import os
import pandas as pd
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# ==========================
# 1. Load merged dataset
# ==========================
data_file = "merged_dataset_with_classes.csv"  # your CSV
df = pd.read_csv(data_file)

# Ensure environmental features are float
env_features = ['AverageTemperature', 'Precipitation', 'FreezeThawCycles',
                'Humidity', 'WindSpeed', 'SolarRadiation']
for col in env_features:
    df[col] = df[col].astype(np.float32)

# ==========================
# 2. PyTorch Dataset
# ==========================
class RoadDamageDataset(Dataset):
    def __init__(self, df, img_size=224):
        self.df = df
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor()
        ])
        self.env_features = env_features

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['image_path']).convert('RGB')
        img = self.transform(img)

        # Env tensor
        env = torch.tensor(row[self.env_features].values.astype(np.float32), dtype=torch.float32)

        target = torch.tensor(row['DamageScore'], dtype=torch.float32)
        cls = torch.tensor(int(row['class']), dtype=torch.long)
        return img, env, target, cls

dataset = RoadDamageDataset(df)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# ==========================
# 3. CNN+RNN model
# ==========================
class CNNRNNModel(nn.Module):
    def __init__(self, env_dim=6, hidden_dim=128, num_classes=3):
        super().__init__()
        # CNN for images
        self.cnn = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.cnn.fc = nn.Identity()  # remove last fc
        # RNN for combined features
        self.rnn = nn.LSTM(input_size=512 + env_dim, hidden_size=hidden_dim, batch_first=True)
        self.fc_out = nn.Linear(hidden_dim, num_classes)

    def forward(self, img, env):
        img_feat = self.cnn(img)  # [batch, 512]
        x = torch.cat([img_feat, env], dim=1).unsqueeze(1)  # [batch, seq_len=1, features]
        _, (h_n, _) = self.rnn(x)  # h_n: [1, batch, hidden_dim]
        out = self.fc_out(h_n.squeeze(0))
        return out

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CNNRNNModel(env_dim=len(env_features), num_classes=len(df['class'].unique())).to(device)

# Loss and optimizer
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

# ==========================
# 4. Training loop (1 epoch)
# ==========================
model.train()
for imgs, envs, _, labels in loader:
    imgs, envs, labels = imgs.to(device), envs.to(device), labels.to(device)
    optimizer.zero_grad()
    outputs = model(imgs, envs)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()
print("Training done!")

# ==========================
# 5. Save model
# ==========================
torch.save(model.state_dict(), "rnn_road_damage.pt")
print("Model saved as rnn_road_damage.pt")


