import json, os
import pandas as pd
from sqlalchemy import create_engine, text

URL = os.getenv("DATABASE_URL", "sqlite:///gridmind.db")  # e.g. postgresql+psycopg2://user:pw@localhost/gridmind
_engine = create_engine(URL)


def save_demand(df):
    try:
        df.drop(columns=["injected_anomaly"], errors="ignore").to_sql("demand", _engine, if_exists="replace", index=False)
    except Exception as e:
        print("DB skipped:", e)


def log_run(name, payload):
    try:
        with _engine.begin() as c:
            c.execute(text("CREATE TABLE IF NOT EXISTS runs (name TEXT, payload TEXT)"))
            c.execute(text("INSERT INTO runs VALUES (:n,:p)"), {"n": name, "p": json.dumps(payload, default=str)})
    except Exception as e:
        print("DB skipped:", e)
