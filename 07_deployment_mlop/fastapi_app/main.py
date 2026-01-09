"""FastAPI 推理服务（示例）
启动：
    uvicorn 07_deployment_mlop.fastapi_app.main:app --reload

测试：
    curl http://127.0.0.1:8000/health
    curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"x": [1.0, 2.0, 3.0]}'
"""
from __future__ import annotations
from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import List
import numpy as np

app = FastAPI(title="AI101 Inference API", version="0.1.0")


class PredictIn(BaseModel):
    x: List[float] = Field(..., description="Input vector")


class PredictOut(BaseModel):
    y: float
    detail: str


# 这里用一个“假模型”：y = 2*mean(x) + 1（教学用）
def model_predict(x: np.ndarray) -> float:
    return float(2.0 * x.mean() + 1.0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictOut)
def predict(payload: PredictIn):
    x = np.asarray(payload.x, dtype=np.float32)
    y = model_predict(x)
    return PredictOut(y=y, detail="demo model: y = 2*mean(x)+1")
