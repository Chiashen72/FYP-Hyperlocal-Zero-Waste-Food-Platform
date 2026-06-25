# Hyperlocal Zero-Waste Food Sharing Platform Using IoT and Edge AI

**Author:** Lim Chia Shen (1221101653)  
**Institution:** Multimedia University, Faculty of Information Science and Technology  
**Supervisor:** Dr. Subarmaniam A/L Kannan  
**Submission:** June 2026  

---

## Project Overview

An Edge AI and IoT platform that automatically verifies food freshness
using a MobileNetV2 deep learning model and an MQ-135 gas sensor,
deployed on a Raspberry Pi 4 Model B. Implements First-Expire-First-Out
(FEFO) logistics via a Flask community web dashboard.

### Key Results

| Metric | Value |
|---|---|
| Test Accuracy | 100% (94 images, zero misclassifications) |
| Precision / Recall / F1 | 1.00 / 1.00 / 1.00 (both classes) |
| Model Size (Float32) | 8.73 MB |
| Model Size (Int8 Quantized) | 2.54 MB (70.9% reduction) |
| Pi Inference Latency | ~620ms (PyTorch TorchScript on ARM) |
| Hardware Cost | Under RM 500 |

---

## Hardware Specification

### Training Environment
| Component | Specification |
|---|---|
| Operating System | Linux Mint 64-bit |
| Python Version | Python 3.12.3 |
| Processor | CPU only — no GPU used |
| Framework | PyTorch 2.x |

### Edge Deployment Device
| Component | Specification |
|---|---|
| Device | Raspberry Pi 4 Model B |
| RAM | 4GB |
| OS | Raspberry Pi OS 64-bit (Debian Bullseye) |
| Python | Python 3.13 |
| Camera | IMX219 8MP Sony, CSI ribbon cable interface |
| Gas Sensor | MQ-135 via MCP3008 10-bit SPI ADC |
| Voltage Divider | 1K ohm + 2K ohm resistors on breadboard |
| Network | WiFi — same LAN as laptop (192.168.x.x) |
| Pi IP Address | 10.168.67.252 |
| Laptop IP Address | 10.168.67.13:5000 |

---

## Repository Structure
FYP-Hyperlocal-Zero-Waste-Food-Platform/

├── train.py                      # Model training script

├── evaluate_test.py              # Test set evaluation + confusion matrix

├── export_torchscript.py         # Export model to TorchScript for Pi

├── edge_inference.py             # Raspberry Pi main scanning script

├── app.py                        # Flask web dashboard backend

├── plot_training.py              # Generate training accuracy graph

├── run_thesis_benchmark.py       # Generate benchmark comparison table

├── generate_all_results.sh       # Regenerate all report figures and tables

├── requirements.txt              # Pinned Python dependencies

├── datasets.md                   # Dataset sources and citations

├── LimChiaShen_ref.bib           # BibTeX references

├── configs/

│   └── train_config.yaml         # Training hyperparameter configuration

├── src/

│   ├── food_model.py             # MobileNetV2 model class definition

│   ├── preprocess.py             # Dataset preprocessing and splitting

│   └── optimize.py               # Post-Training Static Quantization

├── data/

│   ├── food_platform.db          # SQLite community listings database

│   └── uploads/                  # Dashboard scan images

└── results/

├── final_models/             # Trained model weight files

├── figures/                  # Generated report figures

├── model_benchmark.csv       # Algorithm comparison table

└── thesis_comparison_table.csv
---

## Trained Model Weights

Model files are included in `results/final_models/`:

| File | Size | Description |
|---|---|---|
| `mobilenet_v2_best.pth` | 8.8 MB | Final Float32 trained model |
| `mobilenet_v2_quantized.pth` | 2.6 MB | Int8 Post-Training Quantized model |
| `mobilenet_v2_edge.pt` | 9.1 MB | TorchScript model for Pi deployment |
| `efficientnet_b0_best.pth` | 8.8 MB | Phase 1 comparison baseline |
| `mobilenet_v3_large_best.pth` | 17 MB | Phase 1 comparison baseline |
| `shufflenet_v2_x1_0_best.pth` | 5.0 MB | Phase 1 comparison baseline |
| `squeezenet1_0_best.pth` | 2.9 MB | Phase 1 comparison baseline |

> ResNet-50 baseline (90MB) excluded from repository due to GitHub
> size limits. Available upon request.

---

## Training Configuration

Located in `configs/train_config.yaml`:

```yaml
project: "food_freshness"
data:
  train_data_dir: "data/processed/train"
  val_data_dir: "data/processed/val"
  batch_size: 16
model:
  base_model: "mobilenet_v2"
training:
  learning_rate: 0.001
  epochs: 15
  device: "cpu"
```

**Random Seed:** 42 (set in train.py for full reproducibility)

---

## Dataset

| Source | Details |
|---|---|
| Primary | Kaggle Fruits Fresh and Rotten Dataset |
| Kaggle URL | https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification |
| Local Photos | Malaysian food photos collected using IMX219 camera |
| Local DOI | https://doi.org/10.5281/zenodo.20843858 |

### Dataset Statistics
| Split | Total | Fresh | Rotten |
|---|---|---|---|
| Training | 658 | 314 | 344 |
| Validation | 188 | 90 | 98 |
| Test | 94 | 44 | 50 |
| **Total** | **940** | **448** | **492** |

**Food Categories:** Apple, Banana, Bread, Mango, Potato, Tomato

---

## Reproduction Steps

### 1. Clone the Repository
```bash
git clone https://github.com/Chiashen72/FYP-Hyperlocal-Zero-Waste-Food-Platform.git
cd FYP-Hyperlocal-Zero-Waste-Food-Platform
```

### 2. Create Virtual Environment and Install Dependencies
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Download Dataset
- Download from Kaggle: https://www.kaggle.com/datasets/sriramr/fruits-fresh-and-rotten-for-classification
- Place raw images in `data/raw/` following this structure:
data/raw/

├── freshapples/

├── rottenapples/

├── freshbanana/

├── rottenbanana/

├── freshmango/

├── rottenmango/

├── freshpotato/

├── rottenpotato/

├── freshtomato/

├── rottentomato/

├── freshbread/

└── rottenbread/

### 4. Preprocess Dataset
```bash
python3 src/preprocess.py
```
This splits the raw images into train/val/test folders under `data/processed/`.

### 5. Train the Model
```bash
python3 train.py
```
- Random seed: 42
- Config: `configs/train_config.yaml`
- Expected output: `results/checkpoints/mobilenet_v2_best.pth`
- Expected accuracy: ~100% on test set

### 6. Evaluate on Test Set
```bash
python3 evaluate_test.py
```
Expected output:
Test Accuracy: 100.00%

Precision: 1.00 | Recall: 1.00 | F1: 1.00

Confusion Matrix:

[[44  0]

[ 0 50]]

### 7. Apply Post-Training Static Quantization
```bash
python3 src/optimize.py
```
- Input: `results/checkpoints/mobilenet_v2_best.pth` (8.73 MB)
- Output: `results/checkpoints/mobilenet_v2_quantized.pth` (2.54 MB)
- Size reduction: 70.9% with zero accuracy loss

### 8. Export to TorchScript for Raspberry Pi
```bash
python3 export_torchscript.py
```
- Output: `results/final_models/mobilenet_v2_edge.pt`
- Copy this file to Raspberry Pi before running edge inference

### 9. Regenerate All Report Figures and Tables
```bash
bash generate_all_results.sh
```
Saves all figures to `results/figures/` and tables to `results/*.csv`

### 10. Run Flask Dashboard (Laptop)
```bash
python3 app.py
```
Access dashboard at: `http://localhost:5000`

### 11. Run Edge Inference (Raspberry Pi Only)

First copy the model to Pi:
```bash
scp results/final_models/mobilenet_v2_edge.pt pi@10.168.67.252:~/Desktop/hyperlocal_edge/
```

Then SSH into Pi and run:
```bash
ssh pi@10.168.67.252
cd ~/Desktop/hyperlocal_edge
source venv/bin/activate
python3 edge_inference.py
```

Press ENTER to scan each food item. Results are automatically sent
to the Flask dashboard via HTTP POST.

---

## System Architecture
[IMX219 Camera] ──┐

├──► [Raspberry Pi 4] ──HTTP POST──► [Laptop Flask Server]

[MQ-135 + ADC] ───┘    (Edge Inference)               (Community Dashboard)

(MobileNetV2)                  (FEFO Listings)

(Fusion Logic)                 (Claim System)
---

## Sensor Fusion Logic

| Camera Result | Gas Voltage | Final Decision | Note |
|---|---|---|---|
| Fresh | Below 1.5V | Fresh | Visual Only |
| Fresh | Above 1.5V | Rotten | GAS OVERRIDE |
| Rotten | Below 1.5V | Rotten | Visual Only |
| Rotten | Above 1.5V | Rotten | Multimodal Confirmation |

Gas voltage formula: `V = (raw_reading / 1023) × 3.3`  
Threshold: **1.5V** (calibrated for MQ-135 on 3.3V ADC pipeline)

---

## Known Limitations

- PyTorch TorchScript on ARM gives ~620ms latency vs <15ms TFLite target
- Gas sensor threshold calibrated under ambient conditions only
- Fixed 5-day shelf life for all food types regardless of category
- Laptop dashboard uses simulated gas readings (real sensor on Pi only)

---

## Citation

If you use this work, please cite:
Lim, C. S. (2026). Hyperlocal Zero-Waste Food Sharing Platform

Using IoT and Edge AI. Final Year Project, Multimedia University.

https://github.com/Chiashen72/FYP-Hyperlocal-Zero-Waste-Food-Platform
---

## License

This project is submitted as academic work for Multimedia University FYP2.
All rights reserved. Contact the author for usage permissions.

---

## Hardware Documentation

### Training Environment
Trained on: Intel Core i5-1135G7 @ 2.40GHz (11th Gen), 16GB RAM

OS: Linux Mint 22.1 (xia), 64-bit

Python: 3.12.3

Framework: PyTorch 2.x (CPU only, no GPU)

No GPU acceleration used — transfer learning on CPU is sufficient

for this dataset size.

### Edge Inference Environment
Edge inference on: Raspberry Pi 4 Model B, 4GB RAM

OS: Raspberry Pi OS 64-bit (Debian Bullseye)

Python: 3.13

Runtime: PyTorch TorchScript (ARM Cortex-A72 @ 1.8GHz)

Camera: Sony IMX219 8MP via 15-pin CSI ribbon cable

Gas Sensor: MQ-135 via MCP3008 10-bit SPI ADC @ 1.35MHz

Voltage Divider: 1K ohm + 2K ohm resistors (5V to 3.3V step-down)

Average inference latency: ~620ms (PyTorch ARM, no NEON acceleration)

Note: TFLite conversion expected to reduce latency to <15ms

