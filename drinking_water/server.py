"""API untuk perangkat IoT: uvicorn server:app --host 0.0.0.0 --port 8000"""
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from predict import predict

app = FastAPI(title="Water Quality Predictor")

class Reading(BaseModel):
    ph: float
    turbidity: float
    tds: float
    temp: float
    air_temp: Optional[float] = None

@app.post("/predict")
def run(r: Reading):
    try:
        return predict(r.ph, r.turbidity, r.tds, r.temp, r.air_temp)
    except ValueError as e:
        raise HTTPException(422, str(e))
