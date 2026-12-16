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
# 1. Load dataset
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
    def __init__(self, df, img_size=64):  # smaller size for faster GAN
        self.df = df
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])
        self.env_features = env_features

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['image_path']).convert('RGB')
        img = self.transform(img)
        env = torch.tensor(row[self.env_features].values.astype(np.float32), dtype=torch.float32)
        return img, env

dataset = RoadDamageDataset(df)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# ==========================
# 3. Generator: CNN + env
# ==========================
class Generator(nn.Module):
    def __init__(self, env_dim=6, img_channels=3, img_size=64, latent_dim=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.fc_env = nn.Linear(env_dim, latent_dim)
        self.fc = nn.Linear(latent_dim, 256*8*8)
        self.conv = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.ConvTranspose2d(256, 128, 4, 2, 1),  # 8->16
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),   # 16->32
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, img_channels, 4, 2, 1),  # 32->64
            nn.Tanh()
        )

    def forward(self, env):
        x = F.relu(self.fc_env(env))
        x = self.fc(x).view(-1, 256, 8, 8)
        img = self.conv(x)
        return img

# ==========================
# 4. Discriminator: CNN
# ==========================
class Discriminator(nn.Module):
    def __init__(self, img_channels=3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(img_channels, 64, 4, 2, 1),  # 64->32
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),           # 32->16
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),          # 16->8
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(256*8*8, 1)
        )

    def forward(self, img):
        return self.model(img)

# ==========================
# 5. Initialize models
# ==========================
device = "cuda" if torch.cuda.is_available() else "cpu"
gen = Generator(env_dim=len(env_features)).to(device)
disc = Discriminator().to(device)

opt_gen = torch.optim.Adam(gen.parameters(), lr=1e-4, betas=(0.5, 0.999))
opt_disc = torch.optim.Adam(disc.parameters(), lr=1e-4, betas=(0.5, 0.999))

# ==========================
# 6. WGAN Training
# ==========================
n_epochs = 5
clip_value = 0.01

for epoch in range(n_epochs):
    for imgs, envs in loader:
        imgs, envs = imgs.to(device), envs.to(device)

        # ---- Train Discriminator ----
        fake_imgs = gen(envs).detach()
        d_real = disc(imgs).mean()
        d_fake = disc(fake_imgs).mean()
        loss_disc = d_fake - d_real

        opt_disc.zero_grad()
        loss_disc.backward()
        opt_disc.step()

        # Clip discriminator weights
        for p in disc.parameters():
            p.data.clamp_(-clip_value, clip_value)

        # ---- Train Generator ----
        fake_imgs = gen(envs)
        loss_gen = -disc(fake_imgs).mean()

        opt_gen.zero_grad()
        loss_gen.backward()
        opt_gen.step()

    #print(f"Epoch [{epoch+1}/{n_epochs}]  Loss D: {loss_disc.item():.4f}  Loss G: {loss_gen.item():.4f}")

# ==========================
# 7. Save models
# ==========================
torch.save(gen.state_dict(), "gan_generator.pt")
torch.save(disc.state_dict(), "gan_discriminator.pt")
print("Models saved as gan_generator.pt and gan_discriminator.pt")
