# Olivetti Face Classifier — End-to-End MLOps Pipeline

> **PGD MLOps Major Assignment** | Scikit-learn · Flask · Docker · GitHub Actions · Kubernetes

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [Repository Structure](#repository-structure)
3. [Branch Strategy](#branch-strategy)
4. [Setup & Local Run](#setup--local-run)
5. [CI/CD with GitHub Actions](#cicd-with-github-actions)
6. [Docker](#docker)
7. [Kubernetes Deployment](#kubernetes-deployment)
8. [API Reference](#api-reference)

---

## Project Overview

This project builds a complete MLOps pipeline around a face recognition model:

| Component | Technology |
|---|---|
| Dataset | Olivetti Faces (sklearn) — 400 images, 40 classes |
| Model | `DecisionTreeClassifier` (scikit-learn) |
| Model persistence | `joblib` → `savedmodel.pth` |
| Web interface | Flask + Gunicorn |
| Containerisation | Docker |
| CI/CD | GitHub Actions |
| Orchestration | Kubernetes (Minikube) |

---

## Repository Structure

```
.
├── .github/
│   └── workflows/
│       └── ci.yml          # GitHub Actions CI pipeline
├── templates/
│   └── index.html          # Flask HTML template
├── train.py                # Train & save DecisionTreeClassifier
├── test.py                 # Evaluate saved model on test set
├── app.py                  # Flask web application
├── Dockerfile              # Container image recipe
├── deployment.yaml         # Kubernetes Deployment + NodePort Service
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## Branch Strategy

| Branch | Purpose |
|---|---|
| `main` | Stable baseline — README + .gitignore only |
| `dev` | Model code (`train.py`, `test.py`) + CI workflow |
| `docker_cicd` | Flask app + Docker + Kubernetes (branched from `dev`) |

> **Note:** Neither `dev` nor `docker_cicd` is merged back into `main` — as per assignment requirements.

---

## Setup & Local Run

### Prerequisites

- Python 3.11+ (3.14 works locally; Docker uses 3.11)
- Docker Desktop
- Minikube
- kubectl

### 1. Clone and set up virtual environment

```bash
git clone <your-repo-url>
cd <repo-name>
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train.py
# Output: savedmodel.pth created
```

### 3. Evaluate the model

```bash
python test.py
# Output: Test Accuracy: XX.XX%
```

### 4. Run Flask app locally

```bash
python app.py
# Visit http://127.0.0.1:5000
```

---

## CI/CD with GitHub Actions

Every push to any branch triggers the `check_working_repo` job which:

1. Checks out the repository
2. Sets up Python 3.11
3. Caches pip dependencies
4. Installs packages from `requirements.txt`
5. Runs `train.py` → saves `savedmodel.pth`
6. Runs `test.py` → prints test accuracy
7. Uploads `savedmodel.pth` as a downloadable build artifact

Check workflow runs at: `GitHub repo → Actions tab`

---

## Docker

### Build image

```bash
docker build -t YOUR_USERNAME/olivetti-classifier:latest .
```

### Test locally

```bash
docker run -p 5000:5000 YOUR_USERNAME/olivetti-classifier:latest
# Visit http://localhost:5000
```

### Push to Docker Hub

```bash
docker login
docker push YOUR_USERNAME/olivetti-classifier:latest
```

---

## Kubernetes Deployment

### Prerequisites: update image name

Edit `deployment.yaml` line:
```yaml
image: YOUR_DOCKERHUB_USERNAME/olivetti-classifier:latest
```

### Start Minikube

```bash
minikube start
```

### Deploy

```bash
kubectl apply -f deployment.yaml
kubectl get pods          # Should show 3 Running pods
kubectl get services      # Shows NodePort 30007
```

### Access the app

```bash
minikube service olivetti-classifier-service --url
# Opens browser or prints URL
```

### Self-healing demo

```bash
# Delete one pod — Kubernetes immediately creates a replacement
kubectl delete pod <pod-name>
kubectl get pods --watch   # Watch the new pod spin up
```

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Upload form HTML page |
| `/predict` | POST | Accept image, return predicted class JSON |
| `/health` | GET | Liveness/readiness check for Kubernetes |

### `/predict` Response

```json
{
  "predicted_class": 7,
  "confidence": 42.31,
  "message": "Predicted person ID: 7 (confidence: 42.31%)"
}
```

### Error Response

```json
{
  "error": "No file selected."
}
```

---

## Model Details

- **Algorithm:** `DecisionTreeClassifier(random_state=42)`
- **Features:** 4096 pixel values per image (64×64 grayscale, normalised 0–1)
- **Classes:** 40 (person IDs 0–39)
- **Split:** 70% train (280 samples) / 30% test (120 samples), stratified
- **Persistence:** `joblib.dump()` → `savedmodel.pth`

---

*Built for the PGD MLOps Major Assignment.*
