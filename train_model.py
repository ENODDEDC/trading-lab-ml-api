from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


TARGET_COL = "outcome_label"
VALID_TARGETS = {"up_first", "down_first", "none"}

NUM_COLS = [
    "horizon_min",
    "target_up_pct",
    "stop_down_pct",
    "prob_up",
    "prob_down",
    "prob_none",
    "best_ev_pct",
    "feature_momentum5Pct",
    "feature_momentum15Pct",
    "feature_sigma1mPct",
    "feature_expectedMovePct",
    "feature_rsi14",
    "feature_bodyPct",
    "feature_volumeSurge",
    "feature_orderbookImbalance",
    "feature_spreadPct",
    "feature_score",
    "feature_temperature",
    "feature_hitChance",
    "feature_barrierAvgPct",
]

CAT_COLS = [
    "symbol",
    "regime",
    "decision_direction",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Trading Lab model from exported CSV.")
    p.add_argument("--csv", required=True, help="Path to CSV from trading_lab_dataset_export_api.php")
    p.add_argument("--out", default="model.joblib", help="Output model artifact path")
    return p.parse_args()


def to_numeric(df: pd.DataFrame, col: str) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")


def main() -> None:
    args = parse_args()
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if TARGET_COL not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COL}")

    df = df[df[TARGET_COL].isin(VALID_TARGETS)].copy()
    if len(df) < 300:
        raise ValueError(f"Need at least 300 labeled rows, found {len(df)}.")

    for col in NUM_COLS:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = to_numeric(df, col)

    for col in CAT_COLS:
        if col not in df.columns:
            df[col] = "unknown"
        df[col] = df[col].astype(str).fillna("unknown")

    if "entry_time_ms" in df.columns:
        df["entry_time_ms"] = to_numeric(df, "entry_time_ms")
        df = df.sort_values("entry_time_ms")

    x = df[NUM_COLS + CAT_COLS]
    y = df[TARGET_COL].astype(str)

    split = int(len(df) * 0.8)
    x_train, x_test = x.iloc[:split], x.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    pre = ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median"))
            ]), NUM_COLS),
            ("cat", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]), CAT_COLS),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=350,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
        min_samples_leaf=2,
    )

    model = Pipeline(steps=[
        ("pre", pre),
        ("clf", clf),
    ])
    model.fit(x_train, y_train)

    preds = model.predict(x_test)
    proba = model.predict_proba(x_test)
    classes = list(model.named_steps["clf"].classes_)

    acc = accuracy_score(y_test, preds)
    ll = log_loss(y_test, proba, labels=classes)
    print(f"Rows: {len(df)} (train={len(x_train)}, test={len(x_test)})")
    print(f"Accuracy: {acc:.4f}")
    print(f"LogLoss: {ll:.4f}")
    print(classification_report(y_test, preds, digits=4))

    bundle = {
        "estimator": model,
        "feature_cols": NUM_COLS,
        "cat_cols": CAT_COLS,
        "classes": classes,
        "rows": len(df),
    }

    out = Path(args.out)
    joblib.dump(bundle, out)
    print(f"Saved model to: {out}")


if __name__ == "__main__":
    main()
