import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import timm

# ==========================
# 1. Load dataset
# ==========================
data_file = "merged_dataset_with_classes.csv"
df = pd.read_csv(data_file)

env_features = ['AverageTemperature', 'Precipitation', 'FreezeThawCycles',
                'Humidity', 'WindSpeed', 'SolarRadiation']
for col in env_features:
    df[col] = df[col].astype(np.float32)

# ==========================
# 2. Dataset
# ==========================
class RoadDamageDataset(Dataset):
    def __init__(self, df, img_size=224):
        self.df = df
        self.img_size = img_size
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5]*3, [0.5]*3)
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['image_path']).convert('RGB')
        img = self.transform(img)
        env = torch.tensor(row[env_features].values.astype(np.float32), dtype=torch.float32)
        return img, env

dataset = RoadDamageDataset(df)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# ==========================
# 3. ViT Generator
# ==========================
class ViTGenerator(nn.Module):
    def __init__(self, env_dim=6, img_channels=3, img_size=224, vit_model="vit_base_patch16_224"):
        super().__init__()
        self.vit = timm.create_model(vit_model, pretrained=True, num_classes=0)
        self.fc_env = nn.Linear(env_dim, 768)
        self.fc = nn.Linear(768, 768)
        self.to_img = nn.Sequential(
            nn.Linear(768, img_channels * img_size * img_size),
            nn.Tanh()
        )
        self.img_channels = img_channels
        self.img_size = img_size

    def forward(self, env):
        x = F.relu(self.fc_env(env))
        x = F.relu(self.fc(x))
        x = self.to_img(x).view(-1, self.img_channels, self.img_size, self.img_size)
        return x

# ==========================
# 4. Conv Discriminator
# ==========================
class ConvDiscriminator(nn.Module):
    def __init__(self, img_channels=3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(img_channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(512*14*14, 1)
        )

    def forward(self, img):
        return self.model(img)

# ==========================
# 5. Initialize
# ==========================
device = "cuda" if torch.cuda.is_available() else "cpu"
gen = ViTGenerator(env_dim=len(env_features)).to(device)
disc = ConvDiscriminator().to(device)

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

        # ---- Discriminator ----
        fake_imgs = gen(envs).detach()
        d_real = disc(F.interpolate(imgs, (224,224))).mean()
        d_fake = disc(F.interpolate(fake_imgs, (224,224))).mean()
        loss_disc = d_fake - d_real

        opt_disc.zero_grad()
        loss_disc.backward()
        opt_disc.step()

        # Clip weights
        for p in disc.parameters():
            p.data.clamp_(-clip_value, clip_value)

        # ---- Generator ----
        fake_imgs = gen(envs)
        loss_gen = -disc(F.interpolate(fake_imgs, (224,224))).mean()

        opt_gen.zero_grad()
        loss_gen.backward()
        opt_gen.step()

    #print(f"Epoch [{epoch+1}/{n_epochs}]  Loss D: {loss_disc.item():.4f}  Loss G: {loss_gen.item():.4f}")

# ==========================
# 7. Save
# ==========================
torch.save(gen.state_dict(), "vit_generator.pt")
torch.save(disc.state_dict(), "vit_discriminator.pt")
print("ViT GAN models saved successfully!")
