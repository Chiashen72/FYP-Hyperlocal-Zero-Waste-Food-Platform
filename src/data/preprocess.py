import os
import cv2
import argparse
from tqdm import tqdm
from PIL import Image
import random
import shutil

def preprocess_image(image_path, output_size=(224, 224)):
    try:
        image = cv2.imread(image_path)
        if image is None: return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, output_size)
        return image
    except Exception as e:
        return None

def organize_dataset(raw_data_dir, output_dir):
    # Ensure clean output structure
    if os.path.exists(output_dir): shutil.rmtree(output_dir)
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split, '0'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, '1'), exist_ok=True)

    if not os.path.exists(raw_data_dir):
        print(f"Error: {raw_data_dir} not found.")
        return

    raw_folders = [f for f in os.listdir(raw_data_dir) if os.path.isdir(os.path.join(raw_data_dir, f))]
    
    for folder_name in raw_folders:
        folder_lower = folder_name.lower()
        if 'fresh' in folder_lower: target_label = '0' # Fresh
        elif 'rotten' in folder_lower: target_label = '1' # Rotten
        else: continue

        src_folder = os.path.join(raw_data_dir, folder_name)
        
        # --- UPGRADE: Recursive Subfolder Search ---
        images = []
        for root, _, files in os.walk(src_folder):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    images.append(os.path.join(root, file))
        # -------------------------------------------
        
        random.shuffle(images)
        
        # 70/20/10 Split
        n = len(images)
        train_n = int(n * 0.7)
        val_n = int(n * 0.2)
        splits = {'train': images[:train_n], 'val': images[train_n:train_n+val_n], 'test': images[train_n+val_n:]}

        print(f"Processing {folder_name} -> Class {target_label} (Found {n} images)")
        
        for split, imgs in splits.items():
            for img_path in tqdm(imgs, desc=f"{split}"):
                proc = preprocess_image(img_path)
                if proc is not None:
                    # Extract the filename and its immediate parent subfolder
                    base_filename = os.path.basename(img_path)
                    parent_subfolder = os.path.basename(os.path.dirname(img_path))
                    
                    # Create a safe, unique name (e.g., Fresh_Apple_img01.jpg)
                    new_name = f"{folder_name}_{parent_subfolder}_{base_filename}"
                    
                    Image.fromarray(proc).save(os.path.join(output_dir, split, target_label, new_name))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_dir', default='data/raw')
    parser.add_argument('--output_dir', default='data/processed')
    args = parser.parse_args()
    organize_dataset(args.input_dir, args.output_dir)
