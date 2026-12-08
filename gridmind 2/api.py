from fastapi import FastAPI
from pydantic import BaseModel
from engines import get_pipeline, scenario

app = FastAPI(title="GRIDMIND AI API")
js = lambda df: df.assign(**{c: df[c].astype(str) for c in df.columns if str(df[c].dtype).startswith("datetime")}).to_dict("records")


@app.get("/health")
def health(): return {"status": "ok", "source": get_pipeline().df.source.iloc[0]}

@app.get("/forecast")
def forecast():
    p = get_pipeline()
    return {"best_model": p.forecaster.best, "metrics": p.forecaster.metrics.to_dict("records"), "forecast": js(p.forecast7)}

@app.get("/anomalies")
def anomalies(limit: int = 20):
    a = get_pipeline().anomalies
    a = a[a.flag].sort_values("score", ascending=False).head(limit)
    return js(a[["date", "demand_mw", "baseline", "dev_pct", "severity", "context"]].assign(severity=a.severity.astype(str)))

@app.get("/stress")
def stress():
    p = get_pipeline()
    return {"model_metrics": p.stress.metrics, "outlook": js(p.outlook)}

class Scn(BaseModel):
    demand_pct: float = 0
    supply_pct: float = 0
    solar_pct: float = 0
    peak_demand_mw: float | None = None
    supply_mw: float | None = None
    solar_mw: float | None = None

@app.post("/scenario")
def scn(s: Scn):
    d = get_pipeline().df.iloc[-30:]
    return scenario(s.peak_demand_mw or d.peak_mw.mean(), s.supply_mw or d.supply_mw.mean(), s.solar_mw or d.solar_mw.mean(),
                    s.demand_pct, s.supply_pct, s.solar_pct)

@app.get("/brief")
def brief(): return get_pipeline().brief
