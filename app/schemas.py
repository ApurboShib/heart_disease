from pydantic import BaseModel, Field, ConfigDict
from typing import List

class HeartDiseaseInput(BaseModel):
    age: int = Field(..., ge=0, le=120, description="Age in years")
    sex: int = Field(..., ge=0, le=1, description="Sex (0: female, 1: male)")
    cp: int = Field(..., ge=0, le=3, description="Chest pain type (0-3)")
    trestbps: int = Field(..., ge=0, le=200, description="Resting blood pressure (mm Hg)")
    chol: int = Field(..., ge=0, le=600, description="Cholesterol in mg/dl")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (0: false, 1: true)")
    restecg: int = Field(..., ge=0, le=2, description="Resting electrocardiographic results (0-2)")
    thalach: int = Field(..., ge=0, le=250, description="Maximum heart rate achieved")
    exang: int = Field(..., ge=0, le=1, description="Exercise induced angina (0: no, 1: yes)")
    oldpeak: float = Field(..., ge=0, le=10, description="ST depression induced by exercise relative to rest")
    slope: int = Field(..., ge=0, le=2, description="Slope of the peak exercise ST segment")
    ca: int = Field(..., ge=0, le=4, description="Number of major vessels (0-4) colored by fluoroscopy")
    thal: int = Field(..., ge=0, le=3, description="Thalassemia (0: normal, 1: fixed defect, 2: reversible defect)")

    # Pydantic v2 style example for OpenAPI docs
    model_config = ConfigDict(json_schema_extra={
        "example": {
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
        }
    })

class PredictionResponse(BaseModel):
    heart_disease: bool
    probability: float
    model_type: str

class HealthResponse(BaseModel):
    status: str
    message: str

class InfoResponse(BaseModel):
    model_type: str
    feature_names: List[str]
    version: str
