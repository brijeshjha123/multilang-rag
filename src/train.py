import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm
import numpy as np
import json

from dataset import OCTDataset
from model import get_model

# Config
DATA_DIR = "data/OCT2017" # Update this to your local data path
SAVE_DIR = "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EPOCHS = 5
BATCH_SIZE = 16
LR = 1e-4

def train():
    os.makedirs(SAVE_DIR, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    roi_cfg = {'enabled': True, 'k': 40}
    
    # Check if data directory exists
    if not os.path.exists(os.path.join(DATA_DIR, "train")):
        print(f"Error: Data directory {DATA_DIR}/train not found. Please place your OCT2017 dataset in the data folder.")
        return

    train_ds = OCTDataset(os.path.join(DATA_DIR, "train"), transform=transform, roi_cfg=roi_cfg)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model = get_model(num_classes=len(train_ds.classes)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)

    history = {"train_loss": [], "train_acc": []}
    best_loss = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        losses = []
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for x, y in pbar:
            x, y = x.to(DEVICE), y.to(DEVICE)
            
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            
            losses.append(loss.item())
            preds = torch.argmax(out, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
            
            pbar.set_postfix(loss=np.mean(losses), acc=correct/total)

        avg_loss = np.mean(losses)
        avg_acc = correct / total
        history["train_loss"].append(avg_loss)
        history["train_acc"].append(avg_acc)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pth"))

    with open(os.path.join(SAVE_DIR, "history.json"), "w") as f:
        json.dump(history, f, indent=4)
    
    print("Training complete! Model and history saved in results/")

if __name__ == "__main__":
    train()
