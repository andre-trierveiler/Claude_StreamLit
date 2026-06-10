import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.data import load_data
from utils.colors import PALETTE

st.set_page_config(page_title="Superfícies de Vol", layout="wide")
st.title("Superfícies de Volatilidade Implícita")

df = load_data()

col1, col2 = st.columns([2, 2])
with col1:
    tipo_sel = st.radio("Tipo de opção", ["Puts", "Calls", "Ambos"])
with col2:
    bps_limit = st.slider("Filtro BPS (abs)", 50, 500, 250)

tipo_map = {"Calls": ["C"], "Puts": ["V"], "Ambos": ["C", "V"]}
df_filt = df[
    (df["SG_TIPOOPC"].isin(tipo_map[tipo_sel])) &
    (df["MONEYNESS_BPS"].abs() <= bps_limit) &
    df["VOL_IMPLICITA"].notna()
].copy()

df_filt["IV_PCT"] = df_filt["VOL_IMPLICITA"] * 100

# --- 3D Surface ---
st.subheader("Superfície 3D")

if len(df_filt) > 3:
    vctos_sorted = sorted(df_filt["DT_VENCIMENTO"].unique())
    du_map = df_filt.groupby("DT_VENCIMENTO")["DU"].first().to_dict()
    du_vals = sorted(df_filt["DU"].unique())

    xi = np.linspace(df_filt["MONEYNESS_BPS"].min(), df_filt["MONEYNESS_BPS"].max(), 80)
    yi = np.linspace(df_filt["DU"].min(), df_filt["DU"].max(), 40)
    Xi, Yi = np.meshgrid(xi, yi)

    points = df_filt[["MONEYNESS_BPS", "DU"]].values
    values = df_filt["IV_PCT"].values

    try:
        Zi = griddata(points, values, (Xi, Yi), method="cubic")
        nan_mask = np.isnan(Zi)
        if nan_mask.any():
            Zi_lin = griddata(points, values, (Xi, Yi), method="linear")
            Zi[nan_mask] = Zi_lin[nan_mask]
    except Exception:
        Zi = griddata(points, values, (Xi, Yi), method="linear")

    vcto_du_pairs = df_filt.groupby("DT_VENCIMENTO")["DU"].first().reset_index().sort_values("DU")
    ytick_vals = vcto_du_pairs["DU"].tolist()
    ytick_text = [v.strftime("%b/%y") for v in vcto_du_pairs["DT_VENCIMENTO"]]

    fig3d = go.Figure()
    fig3d.add_trace(go.Surface(
        x=xi, y=yi, z=Zi,
        colorscale="RdYlGn_r",
        opacity=0.85,
        showscale=True,
        name="Superfície",
    ))
    fig3d.add_trace(go.Scatter3d(
        x=df_filt["MONEYNESS_BPS"],
        y=df_filt["DU"],
        z=df_filt["IV_PCT"],
        mode="markers",
        marker=dict(size=2, color="#222222", opacity=0.6),
        name="Observado",
    ))
    fig3d.update_layout(
        scene=dict(
            xaxis_title="Moneyness BPS",
            yaxis=dict(title="DU", tickvals=ytick_vals, ticktext=ytick_text),
            zaxis_title="IV (% a.a.)",
        ),
        template="plotly_white",
        height=600,
        title="Superfície de Volatilidade Implícita",
    )
    st.plotly_chart(fig3d, use_container_width=True)
else:
    st.warning("Dados insuficientes para gerar superfície 3D.")

# --- 2D Smiles por Vencimento ---
st.subheader("Smiles por Vencimento (2D)")

vctos = sorted(df_filt["DT_VENCIMENTO"].unique())
n = len(vctos)
colors_series = PALETTE["series"]
color_seq = [colors_series[int(i * (len(colors_series) - 1) / max(n - 1, 1))] for i in range(n)]

fig2d = go.Figure()

symbol_map = {"C": "circle", "V": "triangle-up"}

for i, vcto in enumerate(vctos):
    label = f"{vcto.strftime('%b/%y')} ({du_map.get(vcto, '')}du)"
    sub = df_filt[df_filt["DT_VENCIMENTO"] == vcto].sort_values("MONEYNESS_BPS")
    taxa_di = sub["TAXA_DI"].iloc[0]
    sub_x = sub["STRIKE_TX"] - taxa_di

    if tipo_sel == "Ambos":
        for sg, sym in [("C", "circle"), ("V", "triangle-up")]:
            s = sub[sub["SG_TIPOOPC"] == sg]
            if s.empty:
                continue
            fig2d.add_trace(go.Scatter(
                x=s["STRIKE_TX"] - taxa_di,
                y=s["IV_PCT"],
                mode="lines+markers",
                marker=dict(size=5, symbol=sym, color=color_seq[i]),
                line=dict(color=color_seq[i]),
                name=label,
                showlegend=(sg == "C"),
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "Δtaxa: %{x:.3f}<br>IV: %{y:.2f}%<br>"
                    "STRIKE_TX: %{customdata[0]:.3f}<br>"
                    "TAXA_DI: %{customdata[1]:.3f}<extra></extra>"
                ),
                customdata=s[["STRIKE_TX", "TAXA_DI"]].values,
            ))
    else:
        fig2d.add_trace(go.Scatter(
            x=sub_x,
            y=sub["IV_PCT"],
            mode="lines+markers",
            marker=dict(size=5, color=color_seq[i]),
            line=dict(color=color_seq[i]),
            name=label,
            hovertemplate=(
                f"<b>{label}</b><br>"
                "Δtaxa: %{x:.3f}<br>IV: %{y:.2f}%<br>"
                "STRIKE_TX: %{customdata[0]:.3f}<br>"
                "TAXA_DI: %{customdata[1]:.3f}<extra></extra>"
            ),
            customdata=sub[["STRIKE_TX", "TAXA_DI"]].values,
        ))

for ref, dash, color, label in [
    (0, "dash", PALETTE["neutro"], "ATM"),
    (1.0, "dot", PALETTE["neutro"], "+100bps"),
    (-1.0, "dot", PALETTE["neutro"], "−100bps"),
    (2.0, "dashdot", PALETTE["neutro"], "+200bps"),
    (-2.0, "dashdot", PALETTE["neutro"], "−200bps"),
]:
    fig2d.add_vline(x=ref, line_dash=dash, line_color=color,
                    annotation_text=label, annotation_position="top")

fig2d.update_layout(
    title="Smiles por Vencimento",
    xaxis_title="Δtaxa (STRIKE_TX − TAXA_DI, % a.a.)",
    yaxis_title="IV (% a.a.)",
    template="plotly_white",
    height=500,
)
st.plotly_chart(fig2d, use_container_width=True)
