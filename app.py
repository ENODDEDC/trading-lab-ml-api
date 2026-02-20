from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel


MODEL_PATH = Path(os.getenv("MODEL_PATH", "model.joblib"))
APP_MODEL_ID = os.getenv("MODEL_ID", "trading_lab_rf_v1")

app = FastAPI(title="Trading Lab ML API", version="1.0.0")


class MarketPayload(BaseModel):
    last_price: float = 0.0
    spread_pct: float = 0.0
    best_bid: float = 0.0
    best_ask: float = 0.0


class PredictPayload(BaseModel):
    symbol: str
    horizon_min: int
    target_up_pct: float
    stop_down_pct: float
    regime: str = "chop"
    market: MarketPayload
    features: Dict[str, float]


def _heuristic_probs(payload: PredictPayload) -> Dict[str, float]:
    f = payload.features
    score = (
        0.70 * float(f.get("momentum5Pct", 0.0))
        + 0.90 * float(f.get("momentum15Pct", 0.0))
        + 0.35 * (float(f.get("rsi14", 50.0)) - 50.0) / 10.0
        + 0.60 * float(f.get("orderbookImbalance", 0.0))
    )
    regime = (payload.regime or "chop").lower()
    temp = 1.35 if regime == "trend" else (2.0 if regime == "high_vol" else 1.75)
    p_up_hit = 1.0 / (1.0 + np.exp(-(score / temp)))

    hit = float(f.get("hitChance", 0.3))
    hit = float(np.clip(hit, 0.08, 0.95))
    p_up = hit * p_up_hit
    p_down = hit * (1.0 - p_up_hit)
    p_none = max(0.0, 1.0 - hit)
    s = max(1e-9, p_up + p_down + p_none)
    return {"up": p_up / s, "down": p_down / s, "none": p_none / s}


bundle: Dict[str, Any] | None = None
if MODEL_PATH.exists():
    bundle = joblib.load(MODEL_PATH)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "ok": True,
        "model_loaded": bundle is not None,
        "model_path": str(MODEL_PATH),
        "model_id": APP_MODEL_ID,
    }


@app.post("/predict")
def predict(payload: PredictPayload) -> Dict[str, Any]:
    if bundle is None:
        probs = _heuristic_probs(payload)
        return {
            "success": True,
            "model": {
                "id": APP_MODEL_ID,
                "kind": "ml_api_fallback_heuristic",
            },
            "regime": {"name": payload.regime},
            "probabilities": probs,
        }

    feature_cols = bundle["feature_cols"]
    cat_cols = bundle["cat_cols"]
    estimator = bundle["estimator"]
    classes = bundle["classes"]

    row = {
        "symbol": payload.symbol,
        "horizon_min": payload.horizon_min,
        "target_up_pct": payload.target_up_pct,
        "stop_down_pct": payload.stop_down_pct,
        "regime": payload.regime,
        "spread_pct": payload.market.spread_pct,
    }
    row.update(payload.features)

    df = pd.DataFrame([row])
    for c in feature_cols:
        if c not in df.columns:
            df[c] = 0.0
    for c in cat_cols:
        if c not in df.columns:
            df[c] = "unknown"

    x = df[feature_cols + cat_cols]
    p = estimator.predict_proba(x)[0]
    prob_map = {str(cls): float(prob) for cls, prob in zip(classes, p)}

    p_up = float(prob_map.get("up_first", 0.0))
    p_down = float(prob_map.get("down_first", 0.0))
    p_none = float(prob_map.get("none", 0.0))
    s = max(1e-9, p_up + p_down + p_none)

    return {
        "success": True,
        "model": {
            "id": APP_MODEL_ID,
            "kind": "random_forest_multiclass",
        },
        "regime": {"name": payload.regime},
        "probabilities": {
            "up": p_up / s,
            "down": p_down / s,
            "none": p_none / s,
        },
    }
