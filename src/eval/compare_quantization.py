import torch
import os
import time
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from src.models.food_model import FoodFreshnessClassifier

TEST_DIR = 'data/processed/test'
MODEL_NAME = 'mobilenet_v2'
DEVICE = torch.device('cpu')

def evaluate(model, loader, description):
    print(f"Testing {description}...")
    correct = 0
    total = 0
    start_time = time.time()
    with torch.no_grad():
        for data, target in loader:
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    end_time = time.time()
    accuracy = 100 * correct / total
    latency = (end_time - start_time) / total * 1000
    return accuracy, latency

def load_quantized_model(path):
    # 1. Init
    model = FoodFreshnessClassifier(base_model=MODEL_NAME, num_classes=2, pretrained=False)
    
    # 2. CRITICAL FIX: Switch to Eval mode BEFORE fusing
    model.eval()
    
    # 3. Fuse (Now it will actually work)
    model.base_model.fuse_model()
    
    # 4. Config
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.backends.quantized.engine = 'fbgemm'
    
    # 5. Prepare & Convert
    torch.quantization.prepare(model, inplace=True)
    torch.quantization.convert(model, inplace=True)
    
    # 6. Load Weights
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model

def main():
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    try:
        test_dataset = datasets.ImageFolder(TEST_DIR, transform=transform)
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
    except:
        print("Error: Test data missing.")
        return

    results = []

    # 1. Before Optimization
    path_std = f'results/checkpoints/{MODEL_NAME}_best.pth'
    if os.path.exists(path_std):
        model_std = FoodFreshnessClassifier(base_model=MODEL_NAME, num_classes=2, pretrained=False)
        model_std.load_state_dict(torch.load(path_std, map_location=DEVICE), strict=False)
        model_std.eval()
        acc, lat = evaluate(model_std, test_loader, "Original (Float32)")
        size = os.path.getsize(path_std) / (1024 * 1024)
        results.append({"State": "Before Optimization", "Acc": f"{acc:.2f}%", "Lat": f"{lat:.2f}ms", "Size": f"{size:.2f}MB"})

    # 2. After Optimization
    path_q = f'results/checkpoints/{MODEL_NAME}_quantized.pth'
    if os.path.exists(path_q):
        try:
            model_q = load_quantized_model(path_q)
            acc, lat = evaluate(model_q, test_loader, "Quantized (Int8)")
            size = os.path.getsize(path_q) / (1024 * 1024)
            results.append({"State": "After Optimization", "Acc": f"{acc:.2f}%", "Lat": f"{lat:.2f}ms", "Size": f"{size:.2f}MB"})
        except Exception as e:
            print(f"Error loading quantized: {e}")

    print("\n=== THESIS VALIDATION TABLE ===")
    print(pd.DataFrame(results))

if __name__ == "__main__":
    main()
