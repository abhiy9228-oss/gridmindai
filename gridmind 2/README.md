# GRIDMIND AI: Intelligent Grid Monitoring & Decision Support

Predict • Detect • Simulate • Decide. Five engines: Demand Forecast, Anomaly Alerts, Grid Stress, Scenario Lab, Decision Brief.

## Run (3 commands)
    pip install -r requirements.txt
    streamlit run app.py              # dashboard (trains engines on first load, ~10 s)
    uvicorn api:app --reload          # optional JSON API, docs at /docs

## Data
- Default: a SYNTHETIC Andhra Pradesh-like daily dataset (2014 to 2024) so the demo runs offline. The app shows a banner when this is active.
- Real data: download "Daily Electricity Demand Data for Indian States" (Zenodo, CC BY 4.0), put the CSV in `data/`, restart.
  The loader looks for a date column plus either a `state` column or an Andhra Pradesh column. If column names differ, adjust `real()` in `data_loader.py`.
  The real dataset has no supply, intraday peak or weather, so the loader uses labelled proxies (peak = 1.12 x daily average, supply = trailing quantile of peak, climatology temperature).
- PostgreSQL: `set DATABASE_URL=postgresql+psycopg2://user:pw@localhost/gridmind` (needs `psycopg2-binary`). Default is SQLite.

## Safeguards (as on the slides)
Chronological split (last 365 days held out), all models compared with a seasonal-naive baseline, same-day demand and the stress target kept out of stress features, anomaly flags shown with calendar context, Scenario Lab is arithmetic and labelled as not a power-flow simulation. Stress and anomaly outputs are indicators, never outage predictions.

## Files
`data_loader.py` data | `engines.py` all five engines | `db.py` SQLAlchemy store | `api.py` FastAPI | `app.py` Streamlit
# gridmind
