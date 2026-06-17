import subprocess
import os
import pandas as pd

MODELS = [
    'mobilenet_v2'       # Proposed: Edge-optimized champion
]

results = []

print("=== STARTING THESIS BENCHMARK (3 MODELS) ===")

for m in MODELS:
    print(f"\n[Benchmarking] {m}...")
    
    # 2. THE FIX: Using '-m' forces Python to recognize the 'src' folder
    subprocess.run(["python", "-m", "src.train.train", "--model", m])
    
    # 3. Get Model Size
    pth_path = f"results/checkpoints/{m}_best.pth"
    if os.path.exists(pth_path):
        size_mb = os.path.getsize(pth_path) / (1024 * 1024)
    else:
        size_mb = 0.0
    
    results.append({
        "Model": m,
        "Size (MB)": round(size_mb, 2),
        "Weights Path": pth_path
    })

print("\n=== BENCHMARK RESULTS (COPY TO THESIS) ===")
df = pd.DataFrame(results)
print(df)
df.to_csv("results/model_benchmark.csv", index=False)
