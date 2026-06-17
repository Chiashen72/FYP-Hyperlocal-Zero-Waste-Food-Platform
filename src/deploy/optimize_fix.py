import torch
import os
import copy
from src.models.food_model import FoodFreshnessClassifier

def quantize_static(model_name='mobilenet_v2'):
    print(f"\n=== STATIC QUANTIZATION FOR {model_name} ===")
    
    # 1. Setup Backend
    torch.backends.quantized.engine = 'fbgemm'
    
    # 2. Initialize the Quantization-Ready Model
    model = FoodFreshnessClassifier(base_model=model_name, num_classes=2, pretrained=False)
    
    # 3. Load your trained weights (Best.pth)
    # strict=False is allowed here because we are loading standard weights into 
    # a quantization-ready wrapper. The main weights (Conv/Linear) will match perfectly.
    path = f'results/checkpoints/{model_name}_best.pth'
    print(f"Loading weights from {path}...")
    model.load_state_dict(torch.load(path, map_location='cpu'), strict=False)
    model.eval()

    # 4. Set Quantization Config
    model.base_model.fuse_model() # Fuses Conv+BN+ReLU for speed
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(model, inplace=True)
    
    # 5. Calibrate (Simulate running the model)
    print("Calibrating...")
    input_tensor = torch.randn(1, 3, 224, 224)
    model(input_tensor)
    
    # 6. Convert to Int8
    print("Converting to Int8...")
    torch.quantization.convert(model, inplace=True)
    
    # 7. Save
    save_path = f'results/checkpoints/{model_name}_quantized.pth'
    torch.save(model.state_dict(), save_path)
    
    # 8. Stats
    size_orig = os.path.getsize(path) / 1e6
    size_quant = os.path.getsize(save_path) / 1e6
    
    print(f"\nSUCCESS!")
    print(f"Original Size: {size_orig:.2f} MB")
    print(f"Quantized Size: {size_quant:.2f} MB")
    print(f"Reduction: {(1 - size_quant/size_orig)*100:.1f}%")

if __name__ == "__main__":
    quantize_static()
