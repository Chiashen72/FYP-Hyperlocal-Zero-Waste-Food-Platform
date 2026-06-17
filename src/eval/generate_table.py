import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from src.models.food_model import FoodFreshnessClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
import pandas as pd
import os
import time
import numpy as np

# CONFIGURATION
MODELS_TO_TEST = [
    'mobilenet_v2', 
    'resnet50', 
    'mobilenet_v3_large', 
    'shufflenet_v2_x1_0', 
    'squeezenet1_0'
]
TEST_DIR = 'data/processed/test'
BATCH_SIZE = 1 # Batch size 1 to measure single-image latency accuratey
DEVICE = torch.device('cpu') # Use CPU to mimic Raspberry Pi behavior

def get_model_size(model_name):
    """Get file size in MB"""
    path = f'results/checkpoints/{model_name}_best.pth'
    if os.path.exists(path):
        return os.path.getsize(path) / (1024 * 1024)
    return 0

def evaluate_model(model_name):
    print(f"Evaluating {model_name}...")
    
    # 1. Load Model
    try:
        model = FoodFreshnessClassifier(base_model=model_name, num_classes=2, pretrained=False)
        path = f'results/checkpoints/{model_name}_best.pth'
        
        if not os.path.exists(path):
            print(f"  -> Warning: Weights not found at {path}")
            return None
            
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
    except Exception as e:
        print(f"  -> Error loading {model_name}: {e}")
        return None

    # 2. Prepare Data
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    try:
        test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    except Exception as e:
        print(f"  -> Error loading data: {e}. Check if 'data/processed/test' exists.")
        return None

    # 3. Run Inference
    all_preds = []
    all_labels = []
    latencies = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(DEVICE)
            
            # Measure Time
            start = time.time()
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            end = time.time()
            
            latencies.append((end - start) * 1000) # ms
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())

    # 4. Calculate Metrics
    acc = accuracy_score(all_labels, all_preds) * 100
    prec = precision_score(all_labels, all_preds, average='weighted', zero_division=0) * 100
    rec = recall_score(all_labels, all_preds, average='weighted', zero_division=0) * 100
    avg_latency = np.mean(latencies)
    size_mb = get_model_size(model_name)

    return {
        "Model": model_name,
        "Accuracy (%)": round(acc, 2),
        "Precision (%)": round(prec, 2),
        "Recall (%)": round(rec, 2),
        "Latency (ms)": round(avg_latency, 2),
        "Size (MB)": round(size_mb, 2)
    }

# MAIN LOOP
results = []
print("=== STARTING EVALUATION ===")

for m in MODELS_TO_TEST:
    res = evaluate_model(m)
    if res:
        results.append(res)

# SAVE AND PRINT
if results:
    df = pd.DataFrame(results)
    print("\n=== FINAL COMPARATIVE ANALYSIS TABLE ===")
    print(df.to_string(index=False))
    
    # Save for Thesis
    os.makedirs('results', exist_ok=True)
    df.to_csv('results/thesis_comparison_table.csv', index=False)
    print("\nTable saved to: results/thesis_comparison_table.csv")
else:
    print("No results generated. Did you train the models first?")
