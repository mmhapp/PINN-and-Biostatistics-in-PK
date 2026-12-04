"""Streamlit dashboard for the PINN pharmacokinetics project."""
from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = ROOT / "results" / "theoph" / "results.json"
DEFAULT_DATA = ROOT / "Theoph.csv"


@st.cache_data
def load_results(source: bytes, filename: str) -> pd.DataFrame:
    raw = json.loads(source.decode("utf-8"))
    return pd.DataFrame(raw)


@st.cache_data
def load_observations(source: bytes) -> pd.DataFrame:
    data = pd.read_csv(BytesIO(source))
    required = {"Subject", "Time", "conc"}
    if not required.issubset(data.columns):
        raise ValueError(f"Havaintodatasta puuttuvat sarakkeet: {required - set(data.columns)}")
    return data[data["Time"] > 0].copy()


def bateman(t: np.ndarray, ka: float, ke: float, volume: float, dose: float) -> np.ndarray:
    if ka <= 0 or ke <= 0 or volume <= 0:
        return np.full_like(t, np.nan, dtype=float)
    if np.isclose(ka, ke):
        return dose / volume * ka * t * np.exp(-ke * t)
    return dose * ka / (volume * (ka - ke)) * (np.exp(-ke * t) - np.exp(-ka * t))


st.set_page_config(page_title="PK PINN Dashboard", layout="wide")
st.title("Pharmacokinetics: PINN and NLS")
st.caption("Theoph-aineiston mallisovitukset ja farmakokineettiset tunnusluvut")

left, right = st.columns(2)
with left:
    result_upload = st.file_uploader("Tulosten results.json", type="json")
with right:
    data_upload = st.file_uploader("Havaintodata (CSV)", type="csv")

if result_upload:
    result_bytes, result_name = result_upload.getvalue(), result_upload.name
elif DEFAULT_RESULTS.exists():
    result_bytes, result_name = DEFAULT_RESULTS.read_bytes(), str(DEFAULT_RESULTS)
else:
    st.error("Tuloksia ei löytynyt. Aja pinn_pk.py tai lataa results.json.")
    st.stop()

try:
    results = load_results(result_bytes, result_name)
except Exception as exc:
    st.error(f"Tulostiedoston lukeminen epäonnistui: {exc}")
    st.stop()

if data_upload:
    data_bytes = data_upload.getvalue()
elif DEFAULT_DATA.exists():
    data_bytes = DEFAULT_DATA.read_bytes()
else:
    data_bytes = None

try:
    observations = load_observations(data_bytes) if data_bytes else None
except Exception as exc:
    st.warning(f"Havaintodataa ei voitu lukea: {exc}")
    observations = None

subjects = results["subject"].astype(str).tolist()
selected = st.selectbox("Koehenkilö", subjects)
row = results.loc[results["subject"].astype(str) == selected].iloc[0]
p = row["pinn"]
nls = row.get("nls")

metric_cols = st.columns(5)
for col, label, key, fmt in zip(
    metric_cols,
    ["ka (1/h)", "ke (1/h)", "V (L)", "Puoliintumisaika (h)", "CL (L/h)"],
    ["ka", "ke", "V", "t_half_h", "CL_L_per_h"],
    [".3f", ".3f", ".1f", ".1f", ".2f"],
):
    col.metric(label, format(float(p[key]), fmt))

curve_col, params_col = st.columns([1.7, 1])
with curve_col:
    st.subheader("Pitoisuus–aika-käyrä")
    fig = go.Figure()
    tmax = 25.0
    dose = float(row.get("dose_mg", 0))
    if observations is not None:
        try:
            sid = int(str(selected).split()[-1])
            obs = observations[pd.to_numeric(observations["Subject"], errors="coerce") == sid]
            if not obs.empty:
                tmax = max(float(obs["Time"].max()), 1.0)
                fig.add_trace(go.Scatter(x=obs["Time"], y=obs["conc"], mode="markers", name="Havainnot"))
        except (ValueError, IndexError):
            pass
    times = np.linspace(0, tmax, 300)
    fig.add_trace(go.Scatter(x=times, y=bateman(times, float(p["ka"]), float(p["ke"]), float(p["V"]), dose), name="PINN-parametreilla"))
    if isinstance(nls, dict):
        fig.add_trace(go.Scatter(x=times, y=bateman(times, float(nls["ka"]), float(nls["ke"]), float(nls["V"]), dose), name="NLS-parametreilla", line={"dash": "dash"}))
    fig.update_layout(xaxis_title="Aika (h)", yaxis_title="Pitoisuus (mg/L)", legend_title="Sarja", height=440)
    st.plotly_chart(fig, use_container_width=True)

with params_col:
    st.subheader("PINN vs. NLS")
    methods = ["PINN"] + (["NLS"] if isinstance(nls, dict) else [])
    comparison = pd.DataFrame({"Parametri": ["ka", "ke", "V", "CL", "t½", "AUC∞"], "PINN": [p[k] for k in ["ka", "ke", "V", "CL_L_per_h", "t_half_h", "AUC_inf_mg_h_per_L"]]})
    if isinstance(nls, dict):
        comparison["NLS"] = [nls[k] for k in ["ka", "ke", "V", "CL_L_per_h", "t_half_h", "AUC_inf_mg_h_per_L"]]
        comparison["Suhteellinen ero (%)"] = 100 * (comparison["PINN"] - comparison["NLS"]) / comparison["NLS"]
    st.dataframe(comparison, hide_index=True, use_container_width=True)
    st.metric("PINN RMSE", f"{float(row['rmse_obs_mg_per_L']):.3f} mg/L")
    st.metric("PINN R²", f"{float(row['r2_obs']):.3f}")

st.subheader("Kaikkien koehenkilöiden parametrit")
long = []
for _, result in results.iterrows():
    for method in ("pinn", "nls"):
        vals = result.get(method)
        if isinstance(vals, dict):
            for key in ("ka", "ke", "V", "CL_L_per_h", "t_half_h"):
                long.append({"Koehenkilö": result["subject"], "Menetelmä": method.upper(), "Parametri": key, "Arvo": vals.get(key)})
if long:
    all_params = pd.DataFrame(long)
    parameter = st.selectbox("Vertailtava parametri", all_params["Parametri"].drop_duplicates().tolist())
    st.plotly_chart(px.scatter(all_params[all_params["Parametri"] == parameter], x="Menetelmä", y="Arvo", color="Menetelmä", hover_name="Koehenkilö", title=parameter), use_container_width=True)
    st.download_button("Lataa tulostaulukko (CSV)", results.to_csv(index=False).encode("utf-8"), "pk_results.csv", "text/csv")
