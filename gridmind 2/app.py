import pandas as pd, plotly.graph_objects as go, streamlit as st
from engines import get_pipeline, scenario, CATS

st.set_page_config(page_title="GRIDMIND AI", page_icon="⚡", layout="wide")


@st.cache_resource(show_spinner="Training engines (first load only)...")
def P(): return get_pipeline()


p = P()
df = p.df
COL = {"Normal": "#2E7D32", "Elevated": "#F9A825", "High": "#EF6C00", "Critical": "#C62828"}
st.title("⚡ GRIDMIND AI")
st.caption("Predict • Detect • Simulate • Decide  |  Smart Grids & Energy  |  Andhra Pradesh")
if df.source.iloc[0] == "synthetic":
    st.warning("Running on a SYNTHETIC Andhra Pradesh-like dataset. Drop the Zenodo CSV into ./data to use real data.")

t1, t2, t3, t4, t5, t6 = st.tabs(["Overview", "Demand Forecast", "Anomaly Alerts", "Grid Stress", "Scenario Lab", "Decision Brief"])

with t1:
    last = df.iloc[-1]
    c = st.columns(4)
    c[0].metric("Latest demand (avg MW)", f"{last.demand_mw:,.0f}")
    c[1].metric("Next-day forecast", f"{p.forecast7.demand_mw.iloc[0]:,.0f}")
    c[2].metric("Best model", p.forecaster.best)
    c[3].metric("Worst stress (next 7d)", p.outlook.sort_values("unmet_ratio").iloc[-1].arithmetic_category)
    yrs = st.slider("Years of history", 1, 11, 3)
    d = df[df.date >= df.date.max() - pd.DateOffset(years=yrs)]
    f = go.Figure([go.Scatter(x=d.date, y=d.demand_mw, name="Demand", line=dict(color="#1565C0")),
                   go.Scatter(x=d.date, y=d.supply_mw, name="Supply", line=dict(color="#00897B", dash="dot"))])
    f.update_layout(height=380, yaxis_title="MW", margin=dict(t=10))
    st.plotly_chart(f, width="stretch")

with t2:
    fc = p.forecast7
    s = df.set_index("date").demand_mw.iloc[-60:]
    f = go.Figure([go.Scatter(x=s.index, y=s.values, name="Actual", line=dict(color="#1565C0")),
                   go.Scatter(x=fc.date, y=fc.upper, line=dict(width=0), showlegend=False),
                   go.Scatter(x=fc.date, y=fc.lower, fill="tonexty", fillcolor="rgba(239,108,0,.2)", line=dict(width=0), name="95% band"),
                   go.Scatter(x=fc.date, y=fc.demand_mw, name="Forecast", line=dict(color="#EF6C00", width=3))])
    f.update_layout(height=380, yaxis_title="MW", margin=dict(t=10))
    st.plotly_chart(f, width="stretch")
    pk = fc.loc[fc.demand_mw.idxmax()]
    st.success(f"Peak day in next 7 days: **{pk.date:%A %d %b}** at ~{pk.demand_mw:,.0f} MW")
    st.subheader("Model comparison (chronological split, last 365 days held out)")
    st.dataframe(p.forecaster.metrics.round(2), hide_index=True, width="stretch")

with t3:
    a = p.anomalies
    n = st.slider("Show top N alerts", 5, 50, 15)
    top = a[a.flag].sort_values("score", ascending=False).head(n)
    f = go.Figure([go.Scatter(x=a.date.iloc[-1500:], y=a.demand_mw.iloc[-1500:], name="Demand", line=dict(color="#90A4AE")),
                   go.Scatter(x=top.date, y=top.demand_mw, mode="markers", name="Flagged", marker=dict(color="#C62828", size=9))])
    f.update_layout(height=360, margin=dict(t=10))
    st.plotly_chart(f, width="stretch")
    st.dataframe(top[["date", "demand_mw", "baseline", "dev_pct", "severity", "context"]].assign(demand_mw=top.demand_mw.round(0), baseline=top.baseline.round(0), dev_pct=top.dev_pct.round(1)), hide_index=True, width="stretch")
    st.caption("Indicators for investigation only. Flags are reviewed against calendar context; no accuracy claims since no labelled anomalies exist.")

with t4:
    h = p.stress.history()
    cur = h.iloc[-1]
    st.metric("Latest stress category", cur.category, f"{cur.unmet:.1%} peak unmet")
    f = go.Figure()
    for k in CATS:
        x = h[h.category == k]
        f.add_trace(go.Scatter(x=x.date, y=x.unmet * 100, mode="markers", name=k, marker=dict(color=COL[k], size=4)))
    f.update_layout(height=340, yaxis_title="Peak unmet %", margin=dict(t=10))
    st.plotly_chart(f, width="stretch")
    st.subheader("7-day stress outlook")
    o = p.outlook.copy(); o["unmet_%"] = (o.unmet_ratio * 100).round(2)
    o[["est_peak_mw", "assumed_supply_mw"]] = o[["est_peak_mw", "assumed_supply_mw"]].round(0)
    st.dataframe(o.drop(columns="unmet_ratio"), hide_index=True, width="stretch")
    m = p.stress.metrics
    st.caption(f"Random Forest classifier, chronological holdout: accuracy {m['accuracy']:.2f}, macro-F1 {m['macro_f1']:.2f}. "
               "Target and same-day demand excluded from features.")

with t5:
    st.subheader("What-if Scenario Lab")
    base = st.radio("Baseline", ["Latest 30 days (from data)", "Slide example (1000 MW demand, 1050 MW supply)"], horizontal=True)
    if base.startswith("Slide"): pd_, sp_, so_ = 1000.0, 1050.0, 150.0
    else:
        l = df.iloc[-30:]; pd_, sp_, so_ = float(l.peak_mw.mean()), float(l.supply_mw.mean()), float(l.solar_mw.mean())
    c1, c2, c3 = st.columns(3)
    dp = c1.slider("Demand change %", -20, 50, 20)
    sup = c2.slider("Supply change %", -40, 20, 0)
    sol = c3.slider("Solar output change %", -60, 60, 0)
    r = scenario(pd_, sp_, so_, dp, sup, sol)
    f = go.Figure(go.Bar(x=["Baseline demand", "Scenario demand", "Scenario supply"],
                         y=[r["baseline_demand_mw"], r["scenario_demand_mw"], r["scenario_supply_mw"]],
                         marker_color=["#90A4AE", "#EF6C00", "#00897B"], text=[f"{v:,.0f}" for v in
                         [r["baseline_demand_mw"], r["scenario_demand_mw"], r["scenario_supply_mw"]]]))
    f.update_layout(height=340, yaxis_title="MW", margin=dict(t=10))
    st.plotly_chart(f, width="stretch")
    (st.error if r["gap_mw"] < 0 else st.success)(f"{r['status']}: {abs(r['gap_mw']):,.0f} MW  |  stress category: {r['category']}")
    st.caption(r["note"])

with t6:
    st.subheader("Ranked investigation priorities")
    for b in p.brief:
        with st.container(border=True):
            st.markdown(f"**#{b['rank']}  {b['priority']}**")
            st.write(b["evidence"]); st.caption("Suggested action: " + b["suggested_action"])
    st.caption("Built from transparent rules over model outputs. Stress and anomaly indicators, not outage predictions.")
