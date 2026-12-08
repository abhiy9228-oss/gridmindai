"""Data layer. Uses real Zenodo CSV if placed in ./data, else a synthetic Andhra Pradesh-like dataset."""
import glob, os
import numpy as np, pandas as pd

HOLIDAYS = {(1, 1): "New Year", (1, 14): "Sankranti", (1, 26): "Republic Day", (8, 15): "Independence Day",
            (10, 2): "Gandhi Jayanti", (12, 25): "Christmas"}


def synthetic(seed=7):
    rng = np.random.default_rng(seed)
    d = pd.date_range("2014-01-01", "2024-12-31", freq="D")
    t = (d - d[0]).days.values / 365.25
    doy = d.dayofyear.values
    temp = 28 + 6 * np.cos(2 * np.pi * (doy - 130) / 365.25) + rng.normal(0, 1.5, len(d))
    dem = 8600 * 1.035 ** t * (1 + 0.07 * np.cos(2 * np.pi * (doy - 115) / 365.25)) * (1 + 0.012 * (temp - 30))
    dem *= np.where(d.dayofweek == 6, 0.96, np.where(d.dayofweek == 5, 0.985, 1.0))
    dem *= 1 + rng.normal(0, 0.015, len(d))
    for i, dt in enumerate(d):
        if (dt.month, dt.day) in HOLIDAYS:
            dem[i] *= 0.95
    is_inj = np.zeros(len(d), bool)
    idx = rng.choice(np.arange(60, len(d)), 28, replace=False)
    dem[idx] *= rng.choice([-1, 1], 28) * rng.uniform(0.12, 0.24, 28) + 1
    is_inj[idx] = True
    peak = dem * (1.12 + rng.normal(0, 0.01, len(d)))
    firm = 10200 * 1.028 ** t * np.clip(rng.normal(0.97, 0.03, len(d)), 0.86, 1.0)
    solar_inst = np.clip(150 + 520 * t, 0, None)
    solar = solar_inst * np.clip(rng.normal(0.22, 0.06, len(d)), 0.05, 0.35)
    supply = firm + solar
    return pd.DataFrame({"date": d, "demand_mw": dem, "peak_mw": peak, "supply_mw": supply, "solar_mw": solar,
                         "temp_c": temp, "injected_anomaly": is_inj, "source": "synthetic"})


def real(path):
    raw = pd.read_csv(path)
    dc = next(c for c in raw.columns if "date" in c.lower())
    raw[dc] = pd.to_datetime(raw[dc])
    sc = next((c for c in raw.columns if "state" in c.lower()), None)
    if sc:
        raw = raw[raw[sc].str.contains("andhra", case=False, na=False)]
        vc = next(c for c in raw.columns if c not in (dc, sc) and pd.api.types.is_numeric_dtype(raw[c]))
        s = raw.set_index(dc)[vc]
    else:
        vc = next(c for c in raw.columns if "andhra" in c.lower())
        s = raw.set_index(dc)[vc]
    s = s.sort_index().asfreq("D").interpolate()
    if s.median() < 1000:  # values are MU/day -> average MW
        s = s * 1000 / 24
    df = pd.DataFrame({"date": s.index, "demand_mw": s.values})
    doy = df.date.dt.dayofyear
    df["peak_mw"] = df.demand_mw * 1.12  # ASSUMPTION: no intraday data
    df["supply_mw"] = df.peak_mw.rolling(365, min_periods=30).quantile(0.92).bfill()  # ASSUMPTION: supply proxy
    df["solar_mw"] = df.supply_mw * 0.12  # ASSUMPTION
    df["temp_c"] = 28 + 6 * np.cos(2 * np.pi * (doy - 130) / 365.25)  # climatology proxy
    df["injected_anomaly"] = False
    df["source"] = "real"
    return df


def load():
    files = glob.glob(os.path.join(os.path.dirname(__file__), "data", "*.csv"))
    if files:
        try:
            return real(files[0])
        except Exception as e:  # fall back safely
            print("Real CSV not parsed, using synthetic:", e)
    return synthetic()
