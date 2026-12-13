# RunPod Quickstart: Mechanistic Analysis

## 1. Create Pod
1. Go to https://runpod.io/console/pods
2. **New Pod** → **Template**: "PyTorch 2.4 / CUDA 12.4" (or latest)
3. **GPU**: A100 40GB ($1.89/hr) or A40 48GB ($0.99/hr)
4. **Container Disk**: 50 GB
5. **Volume Disk**: 0 GB (not needed)
6. **Deploy** → wait ~30 sec for "Running"
7. Click **Connect** → **Web Terminal** (or copy SSH command)

## 2. On Pod (Web Terminal)
```bash
# Clone your repo (or scp files)
cd /workspace
git clone <your-repo-url> gemma-4-12b-eval
cd gemma-4-12b-eval

# Install deps (1-2 min)
pip install -r requirements_runpod.txt

# Run analysis (5 min)
python runpod_mechanistic_analysis.py
```

## 3. Get Results
```bash
# From YOUR LOCAL machine (PowerShell):
scp -r root@<POD_IP>:/workspace/results ./results

# Or download via RunPod UI: Files tab → results/ → Download
```

## 4. Terminate Pod
- **Important**: Click **Terminate** in RunPod console (not just Stop) to avoid charges
- Cost: ~$0.50 for 15 min on A100

---

## Expected Output
```
/workspace/results/mechanistic/
├── refusal_direction_analysis.png   # 4-panel plot
├── results.json                     # Per-layer numbers
├── base_harmful.npy                 # Raw activations (optional)
├── base_benign.npy
├── ablated_harmful.npy
└── ablated_benign.npy
```

## Key Metric to Check
```
Middle layers (18-51): Ratio << 1 (e.g., 0.05-0.2)
Early/Late layers:     Ratio ≈ 1.0
```
This confirms the "prefrontal lesion" — refusal direction surgically removed from layers 18-51.