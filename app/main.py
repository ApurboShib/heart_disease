from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
import os
from .schemas import HeartDiseaseInput, PredictionResponse, HealthResponse, InfoResponse
# Ensure custom model class is importable for joblib unpickling
from .simple_model import SimpleRiskModel  # noqa: F401

# Initialize FastAPI app
app = FastAPI(
    title="Heart Disease Prediction API",
    description="A simple API for predicting heart disease using machine learning",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load the model (supports scikit-learn estimators and portable simple dict)
model = None
model_path = os.path.join(os.path.dirname(__file__), 'model', 'heart_model.joblib')
try:
    obj = joblib.load(model_path)
    # If it's a portable payload, reconstruct SimpleRiskModel
    if isinstance(obj, dict) and obj.get("__model__") == "simple_linear":
        model = SimpleRiskModel(weights=obj.get("weights"), bias=obj.get("bias", 0.0))
    else:
        model = obj
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

# Feature names expected by the model
FEATURE_NAMES = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

@app.get("/", response_model=HealthResponse)
async def root():
    return HealthResponse(
        status="success",
        message="Heart Disease Prediction API is running!"
    )

@app.get("/health", response_model=HealthResponse)
async def health_check():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return HealthResponse(
        status="healthy",
        message="API is running and model is loaded successfully"
    )

@app.get("/info", response_model=InfoResponse)
async def get_info():
    model_type = type(model).__name__ if model else "Unknown"
    
    return InfoResponse(
        model_type=model_type,
        feature_names=FEATURE_NAMES,
        version="1.0.0"
    )

@app.post("/predict", response_model=PredictionResponse)
async def predict(input_data: HeartDiseaseInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Convert input data to numpy array in the correct order
        features = np.array([[
            input_data.age, input_data.sex, input_data.cp, input_data.trestbps,
            input_data.chol, input_data.fbs, input_data.restecg, input_data.thalach,
            input_data.exang, input_data.oldpeak, input_data.slope, input_data.ca,
            input_data.thal
        ]])
        
        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0][1]
        
        return PredictionResponse(
            heart_disease=bool(prediction),
            probability=float(probability),
            model_type=type(model).__name__
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
