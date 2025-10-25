# Heart Disease Prediction API

A FastAPI application for predicting heart disease using machine learning, containerized with Docker and deployed on Render.

## Features

- FastAPI with automatic Swagger documentation
- Machine learning model (Random Forest) for heart disease prediction
- Docker containerization
- Ready for deployment on Render

## Local Development

### Prerequisites

- Python 3.11+ (works with 3.13 using the local venv steps below)
- Docker and Docker Compose (optional for local run; required for containerized run)

### Running with Docker

1. Install Docker Desktop for macOS if `docker` is not found: https://www.docker.com/products/docker-desktop/
2. Place `heart.csv` (Heart Disease dataset) in the project root (or in `notebooks/`).
3. Create the model file (choose one):

- Notebook: open `notebooks/train_model.ipynb` and run the cell.
- Script: run `python3 train_model.py` from project root (will find `heart.csv` in root or `notebooks/`).
  This will create `app/model/heart_model.joblib`.

4. Build and run with Docker Compose (Compose V2):

```bash
docker compose build
docker compose up
```

### Running locally without Docker

If you don't have Docker yet, you can still run the API locally:

```bash
cd /Users/apurboshib/Heart_disease/heart-disease-prediction
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
# Install a minimal set for local run (avoids heavy builds on Python 3.13)
./.venv/bin/python -m pip install numpy joblib fastapi uvicorn pydantic requests

# Create a model (fallback will be used if heart.csv is absent)
./.venv/bin/python train_model.py

# Start the API
./.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 --app-dir .
```

Then test:

```bash
curl http://localhost:8000/
curl http://localhost:8000/info
```

Note: When running the fallback trainer (no Kaggle CSV), a lightweight model is created
and saved as a portable payload that the API reconstructs at startup.

4. Access the API at `http://localhost:8000`
5. View Swagger documentation at `http://localhost:8000/docs`

### Endpoints

- `GET /` - Root endpoint
- `GET /health` - Health check
- `GET /info` - Model information
- `POST /predict` - Make predictions

### Example Prediction Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 52,
    "sex": 1,
    "cp": 0,
    "trestbps": 125,
    "chol": 212,
    "fbs": 0,
    "restecg": 1,
    "thalach": 168,
    "exang": 0,
    "oldpeak": 1.0,
    "slope": 2,
    "ca": 2,
    "thal": 3
  }'
```

## Deployment on Render

1. Push your code to GitHub
2. Connect your repository to Render
3. Render will automatically detect the Dockerfile and deploy
4. Your API will be available at the provided Render URL

## Model Training

The model is trained on the Heart Disease Dataset from Kaggle using a Random Forest classifier. You can retrain the model using the notebook in the `notebooks/` directory, or run the non-notebook script:

```bash
python3 train_model.py
```

It looks for `heart.csv` in the project root or `notebooks/` and saves `app/model/heart_model.joblib`.
