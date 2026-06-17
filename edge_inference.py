# edge_inference.py 
import cv2
import torch
from torchvision import transforms
from PIL import Image
import time
import spidev

# ── GAS SENSOR SETUP ────────────────────────
spi = spidev.SpiDev()
spi.open(0, 0)
spi.max_speed_hz = 1350000

def read_gas():
    adc = spi.xfer2([1, (8 + 0) << 4, 0])
    raw = ((adc[1] & 3) << 8) + adc[2]
    voltage = (raw / 1023.0) * 3.3
    return raw, voltage

def fuse_decision(visual_label, gas_voltage):
    GAS_THRESHOLD = 1.5
    if gas_voltage > GAS_THRESHOLD:
        if visual_label == "Fresh":
            return "Rotten", "GAS OVERRIDE"
        else:
            return "Rotten", "Multimodal Confirmed"
    return visual_label, "Visual Only"

# ── MODEL SETUP ──────────────────────────────
MODEL_PATH = 'mobilenet_v2_edge.pt'
print(f"Loading AI model from {MODEL_PATH}...")
model = torch.jit.load(MODEL_PATH)
model.eval()
print("Model loaded successfully!")

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

classes = ["Fresh", "Rotten"]

def main():
    print("Starting camera...")
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    
    if not cap.isOpened():
        print("ERROR: Camera not found.")
        return
    
    time.sleep(2)
    print("===================================")
    print("  HYPERLOCAL FOOD SCANNER ACTIVE")
    print("  Press SPACE to scan food")
    print("  Press Q to quit")
    print("===================================")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        cv2.imshow('Food Scanner', frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 32:  
            print("\n[SCANNING]...")
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            tensor = transform(pil_img).unsqueeze(0)
            
            start = time.time()
            with torch.no_grad():
                output = model(tensor)
                _, predicted = output.max(1)
            latency = (time.time() - start) * 1000
            
            visual_label = classes[predicted.item()]
            gas_raw, gas_voltage = read_gas()
            final_label, note = fuse_decision(visual_label, gas_voltage)
            
            print(f"Visual:    {visual_label}")
            print(f"Gas:       {gas_raw} raw / {gas_voltage:.2f}V")
            print(f"Decision:  {final_label} ({note})")
            print(f"Latency:   {latency:.2f}ms")
            print("-" * 35)

        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    spi.close()
    print("System shut down safely.")

if __name__ == "__main__":
    main()
