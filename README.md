# Motion Detection System using Machine Learning

A complete, **beginner-friendly** project that detects motion in video streams using classical Computer Vision + a lightweight **RandomForest** classifier. It runs in **real-time** (webcam/video file) and includes scripts for dataset creation, training, and inference.

## Features
- Real-time motion alert overlay (webcam or video file).
- Frame-difference + optical flow features.
- Small ML pipeline (train -> evaluate -> export `model.pkl`).
- Simple, fast, and explainable.

## Project Structure
```
motion-detection-ml/
├─ requirements.txt
├─ README.md
├─ src/
│  ├─ app/
│  │  └─ run_realtime.py
│  ├─ data/
│  │  ├─ build_dataset.py
│  │  └─ synthetic_generator.py
│  ├─ features/
│  │  └─ features.py
│  ├─ model/
│  │  ├─ train.py
│  │  └─ eval.py
│  └─ utils/
│     └─ io.py
├─ models/
│  └─ (generated after training)
├─ data/
│  ├─ raw/            # put your videos here
│  ├─ interim/        # auto-generated intermediates
│  └─ processed/      # CSV feature sets live here
```

## Quickstart

### 1) Install deps
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2) Prepare data
Place one or more training videos in `data/raw/` (e.g., phone or CCTV footage). Use `.mp4` if possible.

Then extract features + auto-labels:
```bash
python src/data/build_dataset.py --input_dir data/raw --out_csv data/processed/dataset.csv
```

### 3) Train
```bash
python src/model/train.py --csv data/processed/dataset.csv --model_path models/model.pkl
```

### 4) Evaluate (optional)
```bash
python src/model/eval.py --csv data/processed/dataset.csv --model_path models/model.pkl
```

### 5) Run real-time detector
- Webcam:
```bash
python src/app/run_realtime.py --model_path models/model.pkl
```
- Video file:
```bash
python src/app/run_realtime.py --model_path models/model.pkl --video_path path/to/video.mp4
```

> Tip: No labeled data? Use synthetic clips:
```bash
python src/data/synthetic_generator.py --out_dir data/raw --num_clips 5
```

## How it works (short)
We compute robust features from pairs of frames:
- Absolute frame difference statistics (mean, std, changed-pixel ratio).
- Dense optical flow magnitude stats (mean, 95th percentile).
- Bounding box count/area from thresholded motion map.

A small RandomForest learns a thresholded decision boundary to predict **motion** vs **no-motion** per frame. The real-time app shows **MOTION** overlay and draws boxes around moving regions.

## Notes
- The auto-labeler uses a conservative rule (high change ratio) to generate provisional labels. You can edit labels in the produced CSV for better accuracy before training.
- Works best at 640×480 or 720p input; lower resolutions are faster.
- Tested on CPU; no GPU required.
