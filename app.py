from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model import ModelPredictor
import torch
import numpy as np
from typing import List

app = FastAPI(title="DL Model API", version="1.0")

# Load model ONCE at startup
model_predictor = ModelPredictor("model.pt")

class PredictRequest(BaseModel):
    data: List[List[float]]  # Batch of inputs, adjust shape

class PredictResponse(BaseModel):
    predictions: List[List[float]]

@app.post("/predict", response_model=PredictResponse)
async def predict(request: PredictRequest):
    try:
        # Convert to tensor (adjust dims for your model)
        input_tensor = torch.tensor(np.array(request.data), dtype=torch.float32)
        outputs = model_predictor.predict(input_tensor)
        return PredictResponse(predictions=outputs.tolist())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "healthy"}
