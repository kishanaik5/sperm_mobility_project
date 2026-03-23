# 🔬 Sperm Mobility Project

A computer-vision pipeline for **automated sperm detection, tracking, and motility analysis** using YOLOv8 and DeepSORT on microscopy video.

---

## 📋 Requirements

| Requirement | Version |
|---|---|
| **Python** | **3.10** (required) |
| CUDA (optional, for GPU) | 11.8+ |
| OS | macOS / Linux / Windows |

> **⚠️ Python 3.10 is required.** The package versions in `requirements.txt` (PyTorch 2.1.2, Torchvision 0.16.2, NumPy 1.26.4, etc.) are pinned and tested to work specifically with Python 3.10. Using a different Python version may cause dependency conflicts.

---

## 🚀 Setup

### 1. Clone the repository

```bash
git clone git@github.com:kishanaik5/sperm_mobility_project.git
cd sperm_mobility_project
```

### 2. Create a Python 3.10 virtual environment

```bash
python3.10 -m venv sperm_venv
source sperm_venv/bin/activate      # macOS / Linux
# sperm_venv\Scripts\activate       # Windows
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🗂️ Project Structure

```
sperm_mobility_project/
│
├── src/
│   ├── main.py          # Entry point — runs detection + tracking pipeline
│   ├── detector.py      # YOLOv8-based sperm detector
│   ├── tracker.py       # DeepSORT multi-object tracker
│   └── metrics.py       # Motility metrics computation (VCL, VSL, VAP, etc.)
│
├── models/
│   └── weights/         # Model weight files (.pt) — NOT tracked by git
│
├── train/               # Training run artefacts (curves, confusion matrix, etc.)
│
├── input/               # Input video files — NOT tracked by git
│
├── requirements.txt     # Pinned Python dependencies (Python 3.10)
└── README.md
```

---

## ▶️ Usage

```bash
# Activate the virtual environment first
source sperm_venv/bin/activate

# Run the full pipeline on a video
python src/main.py --video input/semen_testing_video.mp4 \
                   --weights models/weights/best.pt
```

---

## 🧠 Model

The YOLOv8 model was trained to detect sperm cells in microscopy footage. Training artefacts (loss curves, PR curves, confusion matrix) are available in the `train/` directory.

**Model weights** (large `.pt` files) are excluded from the repository via `.gitignore`. Download or copy them into `models/weights/` before running the pipeline.

---

## 📦 Key Dependencies

| Package | Version |
|---|---|
| ultralytics (YOLOv8) | 8.2.0 |
| torch | 2.1.2 |
| torchvision | 0.16.2 |
| torchaudio | 2.1.2 |
| deep-sort-realtime | ≥ 1.3.2 |
| opencv-python | 4.8.1.78 |
| numpy | 1.26.4 |

---

## 🤝 Contributing

Pull requests are welcome. Please open an issue first to discuss major changes.

---

## 📄 License

[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)

This project is licensed under the **Apache License, Version 2.0** — you may use, distribute, and modify the code freely, provided you include attribution and the license notice. See the [LICENSE](LICENSE) file for details.
