import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from src.models.food_model import FoodFreshnessClassifier
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np

def evaluate_final_exam():
    print("=== STARTING FINAL EXAM (TEST SET) ===")
    device = torch.device("cpu")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_dataset = datasets.ImageFolder('data/processed/test', transform=transform)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    model = FoodFreshnessClassifier(base_model='mobilenet_v2', num_classes=2).to(device)
    model.load_state_dict(torch.load('results/checkpoints/mobilenet_v2_best.pth', map_location=device))
    model.eval()

    all_preds = []
    all_labels = []

    print(f"Loaded {len(test_dataset)} test images. Grading...")

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(target.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    final_accuracy = 100. * (all_preds == all_labels).sum() / len(all_labels)

    print("\n=========================================")
    print(f"TEST ACCURACY: {final_accuracy:.2f}%")
    print("=========================================")

    print("\n=== CONFUSION MATRIX ===")
    cm = confusion_matrix(all_labels, all_preds)
    print(f"                Predicted Fresh    Predicted Rotten")
    print(f"Actual Fresh    {cm[0][0]:^17} {cm[0][1]:^16}")
    print(f"Actual Rotten   {cm[1][0]:^17} {cm[1][1]:^16}")

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(all_labels, all_preds,
                                target_names=['Fresh', 'Rotten']))

if __name__ == "__main__":
    evaluate_final_exam()
