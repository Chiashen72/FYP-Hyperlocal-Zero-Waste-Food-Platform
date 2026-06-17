import torch
import torch.nn as nn
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader
import pandas as pd
import os
import numpy as np

# CONFIGURATION
# Point this to your actual data folder
DATA_DIR = 'data/processed/test'  
OUTPUT_FILE = 'My_Food_Data.csv'
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def main():
    print(f"--- STARTING FEATURE EXTRACTION ---")
    print(f"Reading images from: {DATA_DIR}")

    # 1. Load Pre-trained MobileNetV2 (The Feature Extractor)
    print("Loading MobileNetV2...")
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    
    # Remove the final classification layer (The "Head")
    # We want the raw features (1280 numbers), not the prediction
    model.classifier = nn.Identity()
    model.to(DEVICE)
    model.eval()

    # 2. Prepare Data Loader
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Check if folder exists
    if not os.path.exists(DATA_DIR):
        print(f"ERROR: Directory '{DATA_DIR}' not found!")
        return

    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    print(f"Found {len(dataset)} images. Processing...")

    # 3. Extract Features
    feature_list = []
    label_list = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(DEVICE)
            
            # Pass image through model to get features
            features = model(inputs)
            
            # Convert to simple numpy array
            features = features.cpu().numpy()
            
            feature_list.append(features)
            label_list.extend(labels.numpy())
            
            print(f"Processed batch...", end='\r')

    # 4. Save to CSV
    # Flatten the list of arrays
    all_features = np.vstack(feature_list)
    
    # Create DataFrame
    # Columns will be f0, f1, ... f1279, Target
    cols = [f"feat_{i}" for i in range(all_features.shape[1])]
    df = pd.DataFrame(all_features, columns=cols)
    df['Target'] = label_list

    # Save
    df.to_csv(OUTPUT_FILE, index=False)
    print(f"\n\nSUCCESS! Features saved to '{OUTPUT_FILE}'")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    print("You can now move this file to your Dashboard's 'data' folder.")

if __name__ == "__main__":
    main()

