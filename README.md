# Handwritten Digit Recognition using CNN with MLOps Pipeline

A production-quality Deep Learning project that recognizes handwritten digits (0–9) using the MNIST dataset. Includes two CNN model versions, full MLflow experiment tracking, a FastAPI REST deployment, Docker containerization, Kubernetes orchestration, and a GitHub Actions CI pipeline.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Folder Structure](#folder-structure)
3. [Quick Start (Linux)](#quick-start-linux)
4. [Installation](#installation)
5. [Training](#training)
6. [MLflow Tracking](#mlflow-tracking)
7. [FastAPI Deployment](#fastapi-deployment)
8. [Docker](#docker)
9. [Kubernetes](#kubernetes)
10. [GitHub Actions CI](#github-actions-ci)
11. [Google Colab](#google-colab)
12. [API Usage](#api-usage)
13. [Model Architecture](#model-architecture)

---

## Project Overview

| Item           | Details                                      |
|----------------|----------------------------------------------|
| Dataset        | MNIST (TensorFlow built-in)                  |
| Framework      | TensorFlow 2.15 / Keras                      |
| Models         | CNN V1 (Simple), CNN V2 (BN + Dropout)       |
| Tracking       | MLflow 2.12                                  |
| API            | FastAPI + Uvicorn                             |
| Containerize   | Docker                                       |
| Orchestrate    | Kubernetes (Minikube)                        |
| CI/CD          | GitHub Actions                               |
| Python         | 3.11+                                        |

---

## Folder Structure

```
handwritten-digit-recognizer/
├── README.md
├── requirements.txt
├── Dockerfile
├── .gitignore
├── data/                        # Placeholder for raw data if needed
├── models/
│   ├── cnn_v1.keras             # Trained Simple CNN
│   └── cnn_v2.keras             # Trained Improved CNN
├── notebooks/
│   └── training.ipynb           # Complete Google Colab notebook
├── training/
│   ├── train_v1.py              # Train CNN V1
│   ├── train_v2.py              # Train CNN V2
│   └── evaluate.py              # Compare both models
├── src/
│   ├── preprocess.py            # Image preprocessing utilities
│   ├── predict.py               # Inference helpers
│   └── utils.py                 # Plotting and evaluation helpers
├── deployment/
│   └── app.py                   # FastAPI application
├── kubernetes/
│   ├── deployment.yaml
│   └── service.yaml
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions workflow
└── mlruns/                      # MLflow tracking directory
```

---

## Quick Start (Linux)

```bash
# Clone repository
git clone https://github.com/your-username/handwritten-digit-recognizer.git
cd handwritten-digit-recognizer

# Create virtual environment
python3.11 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Train both models
python training/train_v1.py
python training/train_v2.py

# Evaluate and compare
python training/evaluate.py

# Launch MLflow UI
mlflow ui --backend-store-uri mlruns --port 5000

# Start FastAPI server
uvicorn deployment.app:app --host 0.0.0.0 --port 8000 --reload

# Test the API
curl -X POST http://localhost:8000/predict -F "file=@path/to/digit.png"
```

---

## Installation

### System Requirements

```bash
# Ubuntu/Debian
sudo apt-get update
sudo apt-get install -y python3.11 python3.11-venv python3-pip \
    libgl1 libglib2.0-0 libsm6 libxrender1 libxext6
```

### Python Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Training

### Train CNN V1 (Simple Baseline)

```bash
python training/train_v1.py
```

CNN V1 Architecture:
- Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dense(128) → Output(10)
- Optimizer: Adam | LR: 0.001 | Epochs: 10 | Batch: 64

### Train CNN V2 (Improved)

```bash
python training/train_v2.py
```

CNN V2 Architecture:
- Block 1: Conv2D(32)×2 + BatchNorm + MaxPool + Dropout(0.25)
- Block 2: Conv2D(64)×2 + BatchNorm + MaxPool + Dropout(0.25)
- Block 3: Conv2D(128) + BatchNorm + MaxPool + Dropout(0.4)
- Head: Dense(256) + BatchNorm + Dropout(0.5) → Output(10)
- Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

### Evaluate Both Models

```bash
python training/evaluate.py
```

Outputs saved to `plots/`:
- `v1_training_history.png` / `v2_training_history.png`
- `v1_confusion_matrix.png` / `v2_confusion_matrix.png`
- `v1_sample_predictions.png` / `v2_sample_predictions.png`
- `model_comparison.png`

---

## MLflow Tracking

### Launch MLflow UI

```bash
# From project root
mlflow ui --backend-store-uri mlruns --port 5000
# Open: http://localhost:5000
```

### Tracked Parameters

| Parameter              | V1       | V2              |
|------------------------|----------|-----------------|
| model_version          | v1       | v2              |
| epochs                 | 10       | up to 30        |
| batch_size             | 64       | 128             |
| learning_rate          | 0.001    | 0.001           |
| optimizer              | adam     | adam            |
| architecture           | Simple   | BN + Dropout    |
| early_stopping_patience| —        | 5               |

### Tracked Metrics

- `test_accuracy`, `test_loss`
- `val_accuracy`, `val_loss`
- Per-epoch: `epoch_accuracy`, `epoch_loss`

---

## FastAPI Deployment

### Run the API Server

```bash
# From project root
uvicorn deployment.app:app --host 0.0.0.0 --port 8000 --reload
```

### Endpoints

| Method | Path       | Description                              |
|--------|------------|------------------------------------------|
| GET    | `/`        | API info and usage instructions          |
| GET    | `/health`  | Model status and uptime                  |
| POST   | `/predict` | Upload image → get digit prediction      |

### Interactive Docs

Open http://localhost:8000/docs for the Swagger UI.

---

## Docker

### Build the Image

```bash
docker build -t digit-recognizer:latest .
```

### Run the Container

```bash
docker run -p 8000:8000 digit-recognizer:latest
```

### Run with Model Volume (recommended)

```bash
docker run -p 8000:8000 \
  -v $(pwd)/models:/app/models \
  digit-recognizer:latest
```

### Test the Container

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -F "file=@digit.png"
```

---

## Kubernetes

### Prerequisites

```bash
# Install minikube
curl -LO https://storage.googleapis.com/minikube/releases/latest/minikube-linux-amd64
sudo install minikube-linux-amd64 /usr/local/bin/minikube

# Install kubectl
sudo apt-get install -y kubectl
```

### Deploy

```bash
# Start minikube
minikube start

# Point Docker to minikube's registry
eval $(minikube docker-env)

# Build image inside minikube
docker build -t digit-recognizer:latest .

# Apply manifests
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml

# Check status
kubectl get pods
kubectl get services

# Access the service
minikube service digit-recognizer-service --url
```

### Useful kubectl Commands

```bash
# View logs
kubectl logs -l app=digit-recognizer --tail=50

# Scale replicas
kubectl scale deployment digit-recognizer --replicas=3

# Delete deployment
kubectl delete -f kubernetes/deployment.yaml
kubectl delete -f kubernetes/service.yaml
```

---

## GitHub Actions CI

The `.github/workflows/ci.yml` pipeline triggers on every push and pull request to `main`.

### Pipeline Steps

1. Checkout code
2. Set up Python 3.11
3. Install system & Python dependencies
4. Verify all imports (TensorFlow, FastAPI, MLflow, OpenCV)
5. Validate all project modules
6. Run MNIST data loading test
7. Check full project file structure
8. Build Docker image
9. Smoke test container health endpoint

---

## Google Colab

Open `notebooks/training.ipynb` in Google Colab:

1. Go to [colab.research.google.com](https://colab.research.google.com)
2. File → Upload notebook → select `notebooks/training.ipynb`
3. Runtime → Change runtime type → Select **GPU (T4)**
4. Runtime → Run all

The notebook:
- Installs all dependencies automatically
- Trains CNN V1 and CNN V2
- Tracks both experiments with MLflow
- Saves models to `/content/handwritten-digit-recognizer/models/`
- Generates all evaluation plots
- Provides download cells for trained models

---

## API Usage

### Predict a Digit

```bash
# Using curl
curl -X POST http://localhost:8000/predict \
     -F "file=@handwritten_7.png"

# Response
{
    "prediction": 7,
    "confidence": 99.84
}
```

### Using Python requests

```python
import requests

with open("digit.png", "rb") as f:
    response = requests.post(
        "http://localhost:8000/predict",
        files={"file": ("digit.png", f, "image/png")}
    )

result = response.json()
print(f"Digit: {result['prediction']}, Confidence: {result['confidence']}%")
```

### Health Check

```bash
curl http://localhost:8000/health

# Response
{
    "status": "healthy",
    "model_loaded": true,
    "model_path": "/app/models/cnn_v2.keras",
    "uptime_seconds": 42.7
}
```

---

## Model Architecture

### CNN V1 — Simple Baseline

```
Input (28×28×1)
    └─ Conv2D(32, 3×3, relu, same)
    └─ MaxPooling2D(2×2)
    └─ Conv2D(64, 3×3, relu, same)
    └─ MaxPooling2D(2×2)
    └─ Flatten
    └─ Dense(128, relu)
    └─ Dense(10, softmax)
```

### CNN V2 — Improved

```
Input (28×28×1)
    └─ Conv2D(32) → BN → Conv2D(32) → BN → MaxPool → Dropout(0.25)
    └─ Conv2D(64) → BN → Conv2D(64) → BN → MaxPool → Dropout(0.25)
    └─ Conv2D(128) → BN → MaxPool → Dropout(0.4)
    └─ Flatten → Dense(256) → BN → Dropout(0.5)
    └─ Dense(10, softmax)
```

---

## License

MIT License. See `LICENSE` for details.
