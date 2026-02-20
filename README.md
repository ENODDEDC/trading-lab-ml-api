# Trading Lab Free ML Pipeline

This folder gives you a fully free workflow:

1. InfinityFree app logs signals/outcomes.
2. Export CSV from your app.
3. Train model in Google Colab.
4. Deploy inference API on Render free tier.
5. Set API URL in `api/config.php` (`$TRADING_LAB_ML_API_URL`).

## 1) Collect data from your app

Your app now logs every Trading Lab signal to `trading_lab_signals`.

- Let it run for days/weeks.
- Outcomes are resolved automatically after horizon expiry.

## 2) Export dataset CSV

Use:

`/api/trading_lab_dataset_export_api.php?format=csv&days=30&only_tradable=0`

Download and store as `dataset.csv`.

## 3) Train in Google Colab (free)

Upload:

- `train_model.py`
- `dataset.csv`

Run:

```bash
pip install -r requirements.txt
python train_model.py --csv dataset.csv --out model.joblib
```

Download `model.joblib`.

## 4) Deploy API on Render (free)

Repo folder should include:

- `app.py`
- `requirements.txt`
- `model.joblib`
- `render.yaml` (optional helper)

Render service settings:

- Runtime: Python
- Build: `pip install -r requirements.txt`
- Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`

Test:

- `GET /health`
- `POST /predict`

## 5) Connect your PHP app

In `api/config.php`:

```php
$TRADING_LAB_ML_API_URL = 'https://your-render-service.onrender.com';
```

When set, `api/trading_lab_signal_api.php` will call external `/predict`.
If Render is sleeping/unavailable, it automatically falls back to local heuristic.

## Request format expected by `/predict`

```json
{
  "symbol": "BTCUSDT",
  "horizon_min": 15,
  "target_up_pct": 0.4,
  "stop_down_pct": 0.3,
  "regime": "chop",
  "market": {
    "last_price": 65000.0,
    "spread_pct": 0.01,
    "best_bid": 64999.5,
    "best_ask": 65000.2
  },
  "features": {
    "momentum5Pct": 0.1,
    "momentum15Pct": 0.2,
    "sigma1mPct": 0.08
  }
}
```

## Notes

- Render free tier may cold-start (first request can be slow).
- InfinityFree remains UI + logging only.
- For production reliability, use a paid VPS later.
