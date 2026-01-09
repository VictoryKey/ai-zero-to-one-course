"""Capstone推理服务：加载joblib模型并提供/predict
启动：
    uvicorn 08_projects.capstone_end_to_end.service.main:app --reload
"""
from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path

app = FastAPI(title="Capstone Service", version="0.1.0")

MODEL = None


class PredictIn(BaseModel):
    age: float
    income: float | None = None
    city: str


@app.on_event("startup")
def load_model():
    global MODEL
    MODEL = joblib.load(Path(__file__).resolve().parents[1] / "artifacts" / "model.joblib")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(x: PredictIn):
    df = pd.DataFrame([{"age": x.age, "income": x.income, "city": x.city}])
    proba = float(MODEL.predict_proba(df)[:, 1][0])
    return {"proba": proba}
