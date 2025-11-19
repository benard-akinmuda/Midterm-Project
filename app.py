# app.py - FastAPI service for porosity prediction
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
import os

# ---------------------------
# Config
# ---------------------------
MODEL_PATH = os.path.join("model", "model.pkl")
FEATURES = ["GR", "DT", "RHOB", "NPHI", "ILD"]  # must match training feature order

# ---------------------------
# FastAPI app & model load
# ---------------------------
app = FastAPI(title="Porosity Predictor", version="1.0")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Run train.py first.")

model = joblib.load(MODEL_PATH)  # expects pipeline that handles scaling

# ---------------------------
# Request schema
# ---------------------------
class PredictRequest(BaseModel):
    GR: float = Field(..., description="Gamma Ray")
    DT: float = Field(..., description="Sonic transit time")
    RHOB: float = Field(..., description="Bulk density")
    NPHI: float = Field(..., description="Neutron porosity")
    ILD: float = Field(..., description="Deep resistivity / ILD")

class PredictResponse(BaseModel):
    porosity: float

# ---------------------------
# Health check
# ---------------------------
@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}

# ---------------------------
# Prediction endpoint
# ---------------------------
@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    # Build DataFrame with same columns/order used in training
    try:
        X = pd.DataFrame([{
            "GR": request.GR,
            "DT": request.DT,
            "RHOB": request.RHOB,
            "NPHI": request.NPHI,
            "ILD": request.ILD
        }], columns=FEATURES)

        # model should be a sklearn pipeline that handles scaling/transform
        pred = model.predict(X)
        poro = float(pred[0])

        # sanity: clip to physically feasible values 0..1 (optional)
        if poro < -0.1 or poro > 1.5:  # warn if unrealistic but still return
            # we choose not to raise to allow for debugging; users can handle it
            pass

        return PredictResponse(porosity=poro)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
