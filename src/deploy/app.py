from flask import Flask, render_template, request, jsonify, send_from_directory
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from src.models.food_model import FoodFreshnessClassifier
from src.deploy.sensor_simulation import GasSensor, fuse_data
import os, sqlite3, time
from datetime import datetime, timedelta

app = Flask(__name__)
BASE_DIR = os.path.abspath(os.getcwd())
app.config['UPLOAD_FOLDER'] = os.path.join(BASE_DIR, 'data', 'uploads')
app.config['DB_PATH'] = os.path.join(BASE_DIR, 'data', 'food_platform.db')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

gas_sensor = GasSensor()

def init_db():
    with sqlite3.connect(app.config['DB_PATH']) as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS listings 
                        (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                         filename TEXT, food_type TEXT, confidence REAL, 
                         gas_level REAL, fusion_note TEXT, status TEXT DEFAULT 'Available',
                         arrival_date DATE DEFAULT CURRENT_DATE,
                         predicted_shelf_life_days INTEGER,
                         predicted_expiry_date DATE,
                         timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
init_db()

# --- MODEL LOADING LOGIC (STATIC QUANTIZATION) ---
device = torch.device('cpu')
q_path = os.path.join(BASE_DIR, 'results/checkpoints/mobilenet_v2_quantized.pth')
std_path = os.path.join(BASE_DIR, 'results/checkpoints/mobilenet_v2_best.pth')

# 1. Initialize the Base Float Model
model = FoodFreshnessClassifier(base_model='mobilenet_v2', num_classes=2, pretrained=False)

if False:  # Disabled quantized model - use standard model
    print(f"Loading Quantized Model (Int8) from {q_path}...")
    
    # === STATIC QUANTIZATION LOADING SEQUENCE ===
    model.eval() # <--- CRITICAL: Must be eval mode for fusion
    model.base_model.fuse_model() # <--- CRITICAL: Fuse layers to match saved weights
    
    model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
    torch.quantization.prepare(model, inplace=True)
    torch.quantization.convert(model, inplace=True)
    
    try:
        model.load_state_dict(torch.load(q_path, map_location=device))
    except Exception as e:
        print(f"CRITICAL ERROR loading quantized model: {e}")
        print("Falling back to standard model...")
        model = FoodFreshnessClassifier(base_model='mobilenet_v2', num_classes=2, pretrained=False)
        model.load_state_dict(torch.load(std_path, map_location=device))

elif os.path.exists(std_path):
    print(f"Loading Standard Model from {std_path}...")
    model.load_state_dict(torch.load(std_path, map_location=device))

else:
    print("WARNING: No model found.")

model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)), 
    transforms.ToTensor(), 
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.route('/')
def index(): return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files: return jsonify({'error': 'No file'})
    file = request.files['file']
    filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{file.filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    
    try:
        # Visual Inference
        start = time.time()
        img = Image.open(filepath).convert('RGB')
        with torch.no_grad():
            outputs = model(transform(img).unsqueeze(0))
            probs = F.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)
        latency = (time.time() - start) * 1000
        
        vis_label = "Fresh" if pred.item() == 0 else "Rotten"
        
        # Multimodal Fusion
        gas_val = gas_sensor.get_reading()
        final_label, note = fuse_data(vis_label, conf.item(), gas_val)
        
        if final_label == "Fresh":
            # --- FEFO TIME CALCULATION ---
            # For now, we assume 'Fresh' items have a 5-day shelf life. 
            # You can link this to a regression model later!
            predicted_shelf_life_days = 5 
            current_date = datetime.now().date()
            predicted_expiry_date = current_date + timedelta(days=predicted_shelf_life_days)
            
            with sqlite3.connect(app.config['DB_PATH']) as conn:
                conn.execute('''INSERT INTO listings 
                                (filename, food_type, confidence, gas_level, fusion_note, 
                                 predicted_shelf_life_days, predicted_expiry_date) 
                                VALUES (?, ?, ?, ?, ?, ?, ?)''', 
                             (filename, final_label, conf.item(), gas_val, note, 
                              predicted_shelf_life_days, predicted_expiry_date))
                             
        return jsonify({'class': final_label, 'confidence': conf.item(), 
                        'gas': f"{gas_val:.2f}V", 'latency': f"{latency:.2f}ms", 
                        'note': note, 'success': True})
    except Exception as e: return jsonify({'error': str(e), 'success': False})

@app.route('/listings')
def get_listings():
    with sqlite3.connect(app.config['DB_PATH']) as conn:
        conn.row_factory = sqlite3.Row
        # THE FEFO FIX: Sort by predicted_expiry_date ASC primarily
        rows = conn.execute("SELECT * FROM listings WHERE status='Available' ORDER BY predicted_expiry_date ASC, confidence DESC").fetchall()
    return jsonify({'listings': [dict(row) for row in rows], 'success': True})

@app.route('/uploads/<filename>')
def uploaded_file(filename): return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/predict_from_pi', methods=['POST'])
def predict_from_pi():
    try:
        final_label = request.form.get('label', 'Unknown')
        confidence = float(request.form.get('confidence', 0))
        gas_val = float(request.form.get('gas', 0))
        note = request.form.get('note', 'Pi Scan')

        file = request.files.get('file')
        if file:
            filename = f"pi_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
        else:
            filename = "no_image.jpg"

        if final_label == "Fresh":
            predicted_shelf_life_days = 5
            current_date = datetime.now().date()
            predicted_expiry_date = current_date + timedelta(days=predicted_shelf_life_days)
            with sqlite3.connect(app.config['DB_PATH']) as conn:
                conn.execute('''INSERT INTO listings 
                                (filename, food_type, confidence, gas_level,
                                 fusion_note, predicted_shelf_life_days, predicted_expiry_date)
                                VALUES (?, ?, ?, ?, ?, ?, ?)''',
                             (filename, final_label, confidence, gas_val,
                              note, predicted_shelf_life_days, predicted_expiry_date))

        print(f"[PI SCAN RECEIVED] {final_label} ({confidence*100:.1f}%) | Gas: {gas_val:.2f}V")
        return jsonify({'success': True, 'message': 'Result received'})

    except Exception as e:
        print(f"[PI SCAN ERROR] {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/claim/<int:listing_id>', methods=['POST'])
def claim_item(listing_id):
    with sqlite3.connect(app.config['DB_PATH']) as conn:
        conn.execute("UPDATE listings SET status='Claimed' WHERE id=?", (listing_id,))
    return jsonify({'success': True})

if __name__ == '__main__': app.run(debug=False, port=5000, host='0.0.0.0')
