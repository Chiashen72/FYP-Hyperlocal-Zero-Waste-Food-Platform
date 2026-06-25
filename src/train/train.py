import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import argparse
import yaml
import time
from tqdm import tqdm
from src.models.food_model import FoodFreshnessClassifier

import random
import numpy as np

# ── Reproducibility Seeds (SEED=42) ──────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
print(f"[INFO] Random seed set to: {SEED}")
# ─────────────────────────────────────────────────────────────────────────────


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for data, target in tqdm(loader, desc="Training", leave=False):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
    return running_loss/len(loader), 100.*correct/total

def validate_epoch(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
    return running_loss/len(loader), 100.*correct/total

def main(config, override_model=None):
    device = torch.device(config['training']['device'])
    model_name = override_model if override_model else config['model']['base_model']
    
    print(f"\n=============================================")
    print(f"   STARTING TRAINING SESSION: {model_name}")
    print(f"=============================================")
    
    transform = transforms.Compose([
        transforms.Resize((224,224)), 
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), 
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    train_dataset = datasets.ImageFolder(config['data']['train_data_dir'], transform=transform)
    val_dataset = datasets.ImageFolder(config['data']['val_data_dir'], transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=config['data']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['data']['batch_size'], shuffle=False)
    
    os.makedirs('results/checkpoints', exist_ok=True)
    
    model = FoodFreshnessClassifier(base_model=model_name, num_classes=2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    
    best_acc = 0.0
    start_time = time.time()
    
    total_epochs = config['training']['epochs']
    
    for epoch in range(total_epochs):
        # --- THE UPGRADE: Clear visibility into the Epochs ---
        print(f"\n[Epoch {epoch+1}/{total_epochs}]")
        
        t_loss, t_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        v_loss, v_acc = validate_epoch(model, val_loader, criterion, device)
        
        print(f"--> Train Loss: {t_loss:.4f} | Train Acc: {t_acc:.2f}%")
        print(f"--> Val Loss:   {v_loss:.4f} | Val Acc:   {v_acc:.2f}%")
        
        if v_acc > best_acc:
            print(f"*** New Best Model Saved! (Score: {v_acc:.2f}%) ***")
            best_acc = v_acc
            torch.save(model.state_dict(), f'results/checkpoints/{model_name}_best.pth')
            
    duration = time.time() - start_time
    print(f"\nFinished {model_name} | Best Val Acc: {best_acc:.2f}% | Total Time: {duration/60:.1f} minutes")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/train_config.yaml')
    parser.add_argument('--model', default=None, help="Override config model")
    args = parser.parse_args()
    with open(args.config) as f: config = yaml.safe_load(f)
    main(config, args.model)
