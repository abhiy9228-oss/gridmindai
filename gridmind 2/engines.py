import numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error
from data_loader import HOLIDAYS, load
import db

try:
    from xgboost import XGBRegressor
except Exception:
    XGBRegressor = None

FEATS = ["lag1", "lag7", "lag14", "roll7", "dow", "month", "sin", "cos"]
CATS = ["Normal", "Elevated", "High", "Critical"]


def _cal(dt):
    doy = dt.dayofyear
    return dt.dayofweek, dt.month, np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)


def _feats(s):
    d = pd.DataFrame({"y": s})
    d["lag1"], d["lag7"], d["lag14"] = s.shift(1), s.shift(7), s.shift(14)
    d["roll7"] = s.shift(1).rolling(7).mean()
    d["dow"], d["month"], d["sin"], d["cos"] = _cal(s.index)
    return d.dropna()


# ---------------- 1. Demand forecast ----------------
class Forecaster:
    def fit(self, s, test_days=365):
        d = _feats(s)
        tr, te = d.iloc[:-test_days], d.iloc[-test_days:]
        models = {"Linear": LinearRegression(),
                  "Random Forest": RandomForestRegressor(150, min_samples_leaf=3, n_jobs=-1, random_state=0),
                  "XGBoost": XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=0)
                  if XGBRegressor else HistGradientBoostingRegressor(random_state=0)}
        rows = [self._row("Seasonal-naive (baseline)", te.y, te.lag7)]
        for n, m in models.items():
            m.fit(tr[FEATS], tr.y)
            rows.append(self._row(n, te.y, m.predict(te[FEATS])))
        self.metrics = pd.DataFrame(rows)
        self.best = self.metrics.iloc[1:].sort_values("RMSE").iloc[0]["Model"]
        self.model = models[self.best].fit(d[FEATS], d.y)  # refit on all data
        self.rmse = float(self.metrics.set_index("Model").loc[self.best, "RMSE"])
        self.test = pd.DataFrame({"actual": te.y, "predicted": self.model.predict(te[FEATS])}, index=te.index)
        self.series = s
        return self

    @staticmethod
    def _row(n, y, p):
        return {"Model": n, "MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))),
                "MAPE %": float(np.mean(np.abs((y - p) / y)) * 100)}

    def forecast(self, horizon=7):
        h = self.series.copy()
        out = []
        for _ in range(horizon):
            dt = h.index[-1] + pd.Timedelta(days=1)
            dow, mo, sn, cs = _cal(dt)
            x = pd.DataFrame([[h.iloc[-1], h.iloc[-7], h.iloc[-14], h.iloc[-7:].mean(), dow, mo, sn, cs]], columns=FEATS)
            p = float(self.model.predict(x)[0])
            h.loc[dt] = p
            out.append((dt, p))
        f = pd.DataFrame(out, columns=["date", "demand_mw"])
        f["lower"], f["upper"] = f.demand_mw - 1.96 * self.rmse, f.demand_mw + 1.96 * self.rmse
        return f


# ---------------- 2. Anomaly alerts ----------------
def detect_anomalies(df, contamination=0.01):
    d = df[["date", "demand_mw"]].copy()
    d["dow"], d["ym"] = d.date.dt.dayofweek, d.date.dt.to_period("M")
    d["baseline"] = d.groupby(["ym", "dow"]).demand_mw.transform("median")  # weekday-aware baseline
    d["dev_pct"] = (d.demand_mw / d.baseline - 1) * 100
    d["dod_pct"] = d.demand_mw.pct_change().fillna(0) * 100
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=0)
    X = d[["dev_pct", "dod_pct"]]
    d["flag"] = iso.fit_predict(X) == -1
    d["score"] = -iso.score_samples(X)

    def ctx(r):
        h = HOLIDAYS.get((r.date.month, r.date.day))
        if h: return f"Holiday: {h}"
        return "Sunday" if r.date.dayofweek == 6 else "No calendar explanation: investigate"
    d["context"] = d.apply(ctx, axis=1)
    d["severity"] = pd.cut(d.dev_pct.abs(), [0, 8, 15, 1e9], labels=["Low", "Medium", "High"])
    return d.drop(columns=["ym"])


# ---------------- 3. Grid stress ----------------
def _cat(r):
    return 0 if r <= 0 else 1 if r < 0.03 else 2 if r < 0.08 else 3


class StressModel:
    F = ["supply_mw", "temp_c", "month", "dow", "dlag1", "dlag7"]

    def _prep(self, df):
        d = df.copy()
        d["unmet"] = np.clip(d.peak_mw - d.supply_mw, 0, None) / d.peak_mw
        d["cat"] = d.unmet.map(_cat)
        d["month"], d["dow"] = d.date.dt.month, d.date.dt.dayofweek
        d["dlag1"], d["dlag7"] = d.demand_mw.shift(1), d.demand_mw.shift(7)  # target & same-day demand kept OUT
        return d

    def fit(self, df, test_days=365):
        d = self._prep(df).dropna()
        tr, te = d.iloc[:-test_days], d.iloc[-test_days:]
        rf = RandomForestClassifier(200, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=0)
        rf.fit(tr[self.F], tr.cat)
        p = rf.predict(te[self.F])
        self.metrics = {"accuracy": accuracy_score(te.cat, p), "macro_f1": f1_score(te.cat, p, average="macro", zero_division=0)}
        self.model = rf.fit(d[self.F], d.cat)
        self.data = self._prep(df)
        self.df = df
        return self

    def history(self):
        d = self.data[["date", "peak_mw", "supply_mw", "unmet", "cat"]].copy()
        d["category"] = d.cat.map(dict(enumerate(CATS)))
        return d

    def outlook(self, fc):
        d = self.df
        sup = d.supply_mw.iloc[-30:].mean()
        ratio = (d.peak_mw / d.demand_mw).iloc[-365:].mean()
        clim = d.groupby(d.date.dt.dayofyear).temp_c.mean()
        hist = d.set_index("date").demand_mw.copy()
        rows = []
        for _, r in fc.iterrows():
            dt = r.date
            hist.loc[dt] = r.demand_mw
            peak = r.demand_mw * ratio
            unmet = max(peak - sup, 0) / peak
            x = pd.DataFrame([[sup, clim.get(dt.dayofyear, 28), dt.month, dt.dayofweek,
                               hist.loc[dt - pd.Timedelta(days=1)], hist.loc[dt - pd.Timedelta(days=7)]]], columns=self.F)
            rows.append({"date": dt, "est_peak_mw": peak, "assumed_supply_mw": sup, "unmet_ratio": unmet,
                         "arithmetic_category": CATS[_cat(unmet)], "ml_category": CATS[int(self.model.predict(x)[0])]})
        return pd.DataFrame(rows)


# ---------------- 4. Scenario lab (transparent arithmetic) ----------------
def scenario(peak_demand, supply, solar, demand_pct=0, supply_pct=0, solar_pct=0):
    nd = peak_demand * (1 + demand_pct / 100)
    ns = (supply - solar) * (1 + supply_pct / 100) + solar * (1 + solar_pct / 100)
    gap = ns - nd
    unmet = max(-gap, 0) / nd
    return {"baseline_demand_mw": peak_demand, "scenario_demand_mw": nd, "baseline_supply_mw": supply,
            "scenario_supply_mw": ns, "gap_mw": gap, "unmet_ratio": unmet,
            "status": "Surplus" if gap >= 0 else "Deficit", "category": CATS[_cat(unmet)],
            "note": "Arithmetic what-if, not a power-flow simulation."}


# ---------------- 5. Decision brief (rule-based, explainable) ----------------
def decision_brief(df, fc, anomalies, outlook):
    items = []
    worst = outlook.sort_values("unmet_ratio", ascending=False).iloc[0]
    if worst.unmet_ratio > 0:
        items.append((100 + worst.unmet_ratio * 100, "Supply shortfall risk",
                      f"{worst.date:%d %b}: est. peak {worst.est_peak_mw:,.0f} MW vs ~{worst.assumed_supply_mw:,.0f} MW supply "
                      f"({worst.unmet_ratio:.1%} unmet, {worst.arithmetic_category}).",
                      "Review reserve procurement and demand-response options for that day."))
    pk = fc.sort_values("demand_mw", ascending=False).iloc[0]
    items.append((60, "Forecast peak day", f"{pk.date:%a %d %b}: ~{pk.demand_mw:,.0f} MW (95% band {pk.lower:,.0f} to {pk.upper:,.0f}).",
                  "Schedule maintenance away from this day."))
    recent = anomalies[anomalies.flag & (anomalies.date >= anomalies.date.max() - pd.Timedelta(days=90))]
    unexpl = recent[recent.context.str.startswith("No calendar")]
    if len(unexpl):
        top = unexpl.sort_values("score", ascending=False).iloc[0]
        items.append((80 + min(abs(top.dev_pct), 20), "Unexplained demand anomaly",
                      f"{len(unexpl)} unexplained flag(s) in last 90 days; largest {top.date:%d %b %Y} ({top.dev_pct:+.1f}% vs baseline).",
                      "Check metering and event logs for that date. Indicator only, not an outage claim."))
    sh = (df.peak_mw > df.supply_mw).iloc[-90:].mean()
    if sh > 0:
        items.append((50 + sh * 50, "Recent stress frequency", f"Peak exceeded supply on {sh:.0%} of the last 90 days.",
                      "Treat as structural; plan capacity or storage."))
    items.sort(key=lambda x: -x[0])
    return [{"rank": i + 1, "priority": t, "evidence": e, "suggested_action": a} for i, (_, t, e, a) in enumerate(items)]


# ---------------- Pipeline ----------------
class Pipeline:
    def __init__(self):
        self.df = load()
        db.save_demand(self.df)
        self.forecaster = Forecaster().fit(self.df.set_index("date").demand_mw)
        self.forecast7 = self.forecaster.forecast(7)
        self.anomalies = detect_anomalies(self.df)
        self.stress = StressModel().fit(self.df)
        self.outlook = self.stress.outlook(self.forecast7)
        self.brief = decision_brief(self.df, self.forecast7, self.anomalies, self.outlook)
        db.log_run("pipeline", {"best_model": self.forecaster.best, "stress_metrics": self.stress.metrics})


_P = None
def get_pipeline():
    global _P
    if _P is None:
        _P = Pipeline()
    return _P
