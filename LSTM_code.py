import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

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
# 2. PyTorch Dataset
# ==========================
class RoadDamageDataset(Dataset):
    def __init__(self, df, target_col='DamageScore', seq_len=1):
        self.df = df
        self.seq_len = seq_len
        self.env_features = env_features
        self.target_col = target_col

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        env = torch.tensor(self.df.iloc[idx][self.env_features].values, dtype=torch.float32)
        env = env.unsqueeze(0)  # sequence length 1
        target = torch.tensor(self.df.iloc[idx][self.target_col], dtype=torch.float32)
        return env, target

dataset = RoadDamageDataset(df)
loader = DataLoader(dataset, batch_size=8, shuffle=True)

# ==========================
# 3. LSTM Model
# ==========================
class LSTMRegressor(nn.Module):
    def __init__(self, input_dim=6, hidden_dim=64, num_layers=1):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]  # last timestep
        out = self.fc(out)
        return out.squeeze()

# ==========================
# 4. Training
# ==========================
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = LSTMRegressor(input_dim=len(env_features)).to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

n_epochs = 10
for epoch in range(n_epochs):
    model.train()
    total_loss = 0
    for envs, targets in loader:
        envs, targets = envs.to(device), targets.to(device)

        preds = model(envs)
        loss = criterion(preds, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * envs.size(0)
    #print(f"Epoch [{epoch+1}/{n_epochs}], Loss: {total_loss/len(dataset):.4f}")

# ==========================
# 5. Save model
# ==========================
torch.save(model.state_dict(), "lstm_model.pt")
print("LSTM model saved successfully!")
