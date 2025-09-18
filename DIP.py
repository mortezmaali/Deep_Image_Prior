# -*- coding: utf-8 -*-
"""
Created on Wed Sep 17 21:13:39 2025

@author: Morteza
"""

# === Mount Google Drive ===
from google.colab import drive
drive.mount('/content/drive')

# === Imports ===
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import peak_signal_noise_ratio as compute_psnr

import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from IPython.display import clear_output

# === Device Setup ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# === Load and Preprocess Image ===
image_path = '/content/drive/My Drive/DIP_F/DIP.jpg'  # <-- update path
img = cv2.imread(image_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (256, 256))
img = img.astype(np.float32) / 255.0

# Add Gaussian noise
noise_std = 0.04
noisy_img = np.clip(img + np.random.normal(0, noise_std, img.shape), 0, 1)

# Display
plt.figure(figsize=(10,4))
plt.subplot(1,2,1); plt.imshow(img); plt.title("Original"); plt.axis('off')
plt.subplot(1,2,2); plt.imshow(noisy_img); plt.title("Noisy"); plt.axis('off')
plt.show()

# === Total Variation Regularization ===
def tv_loss(x):
    return (
        torch.mean(torch.abs(x[:, :, :, :-1] - x[:, :, :, 1:])) +
        torch.mean(torch.abs(x[:, :, :-1, :] - x[:, :, 1:, :]))
    )

# === Residual Block ===
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1)
        )

    def forward(self, x):
        return x + self.block(x)

# === DIP Network with Residuals ===
class DIPResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv2d(3, 64, 3, padding=1), nn.ReLU())
        self.pool1 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.enc2 = nn.Sequential(ResidualBlock(128), ResidualBlock(128))
        self.pool2 = nn.Conv2d(128, 128, 3, stride=2, padding=1)
        self.bottleneck = ResidualBlock(128)
        self.up1 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1 = ResidualBlock(128)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2 = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.pool1(x1)
        x3 = self.enc2(x2)
        x4 = self.pool2(x3)
        x5 = self.bottleneck(x4)
        x6 = self.up1(x5)
        x7 = self.dec1(x6)
        x8 = self.up2(x7)
        return self.dec2(x8)

# === Prepare Tensors ===
target = torch.tensor(noisy_img.transpose(2,0,1)).unsqueeze(0).float().to(device)
gt_tensor = torch.tensor(img.transpose(2,0,1)).unsqueeze(0).float().to(device)

# Learnable Noise Input
learnable_noise = nn.Parameter(torch.rand((1,3,256,256), device=device))

# Model & Optimizer
model = DIPResNet().to(device)
optimizer = optim.Adam(
    [{'params': model.parameters()}, {'params': learnable_noise}], lr=0.001
)
loss_fn = nn.MSELoss()

# === Training Setup ===
num_iter = 5000
log_interval = 100
tv_weight = 1e-4
alpha = 0.98
loss_history = []
running_output = None

# Early stopping
best_psnr = 0
best_output = None
patience = 20
no_improve_count = 0

# === Training Loop ===
for i in range(1, num_iter+1):
    optimizer.zero_grad()
    output = model(learnable_noise)
    loss = loss_fn(output, target) + tv_weight * tv_loss(output)
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())

    with torch.no_grad():
        if running_output is None:
            running_output = output.clone()
        else:
            running_output = alpha * running_output + (1 - alpha) * output

    if i % log_interval == 0 or i == 1 or i == num_iter:
        clear_output(wait=True)
        output_np = running_output.detach().cpu().squeeze().numpy().transpose(1,2,0)
        output_np = np.clip(output_np, 0, 1)
        psnr = compute_psnr(img, output_np, data_range=1.0)
        print(f"Step {i}, PSNR: {psnr:.2f} dB")

        if psnr > best_psnr:
            best_psnr = psnr
            best_output = output_np.copy()
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= patience:
                print(f"Early stopping at step {i} – no PSNR improvement in {patience} intervals.")
                break

        # Visualization
        plt.figure(figsize=(15,4))
        plt.subplot(1,3,1); plt.imshow(noisy_img); plt.title("Noisy Input"); plt.axis('off')
        plt.subplot(1,3,2); plt.imshow(output_np); plt.title(f"DIP Output @ step {i}"); plt.axis('off')
        plt.subplot(1,3,3); plt.plot(loss_history); plt.title("Loss Curve"); plt.xlabel("Step"); plt.ylabel("Loss")
        plt.tight_layout(); plt.show()
