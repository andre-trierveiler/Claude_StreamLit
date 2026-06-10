import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.data import load_data
from utils.colors import PALETTE

st.set_page_config(page_title="Curva ATM", layout="wide")
st.title("Curva ATM — Estrutura a Termo")

df = load_data()

df_atm = (
    df.loc[df.groupby(["DT_VENCIMENTO", "SG_TIPOOPC"])["MONEYNESS_MTM_ABS"].idxmin()]
    .reset_index(drop=True)
)

COLOR_MAP = {"Call": PALETTE["call"], "Put": PALETTE["put"]}

HOVER = {
    "DT_VENCIMENTO": True,
    "STRIKE_TX": ":.3f",
    "VL_PRECO_EXERC": ":,.0f",
    "DU": True,
}

def line(data, x, y, color=None, title="", yformat=None, markers=True):
    fig = px.line(
        data, x=x, y=y, color=color,
        title=title,
        markers=markers,
        color_discrete_map=COLOR_MAP,
        template="plotly_white",
        hover_data=HOVER,
    )
    fig.update_traces(marker=dict(size=7))
    if yformat:
        fig.update_yaxes(ticksuffix=yformat)
    return fig


# --- Build all figures ---

fig1 = line(df_atm, "DT_VENCIMENTO", df_atm["VOL_IMPLICITA"] * 100,
            color="TIPO", title="1 — Vol Implícita ATM", yformat="%")

fig2 = line(df_atm[df_atm["SG_TIPOOPC"] == "V"], "DT_VENCIMENTO", "VL_PRECO_EXERC",
            title="2 — Strike ATM (preço)")

# Fig3: STRIKE_TX vs TAXA_DI (duas séries)
fig3 = go.Figure()
fig3.update_layout(title="3 — Strike Taxa vs Taxa DI", template="plotly_white")
for vcto_data in [df_atm[df_atm["SG_TIPOOPC"] == "V"].sort_values("DT_VENCIMENTO")]:
    fig3.add_trace(go.Scatter(
        x=vcto_data["DT_VENCIMENTO"], y=vcto_data["STRIKE_TX"],
        mode="lines+markers", name="Strike Tx",
        marker=dict(size=7), line=dict(color=PALETTE["put"]),
    ))
    fig3.add_trace(go.Scatter(
        x=vcto_data["DT_VENCIMENTO"], y=vcto_data["TAXA_DI"],
        mode="lines+markers", name="Taxa DI",
        marker=dict(size=7), line=dict(color=PALETTE["taxa_di"]),
    ))

fig4 = line(df_atm, "DT_VENCIMENTO", "DELTA",
            color="TIPO", title="4 — Delta ATM")

fig5 = line(df_atm, "DT_VENCIMENTO", "DELTA_INV",
            color="TIPO", title="5 — Delta ATM — (1−ΔCall) vs ΔPut")
fig5.add_annotation(
    text="* Delta da Call = 1 − Δ", showarrow=False,
    xref="paper", yref="paper", x=0.01, y=-0.12, font=dict(size=10),
)

fig6 = line(df_atm[df_atm["SG_TIPOOPC"] == "V"], "DT_VENCIMENTO", "GAMMA",
            title="6 — Gamma ATM (Puts)")

fig7 = line(df_atm[df_atm["SG_TIPOOPC"] == "V"], "DT_VENCIMENTO", "VEGA",
            title="7 — Vega ATM (Puts)")

fig8 = line(df_atm, "DT_VENCIMENTO", df_atm["THETA"] * 100,
            color="TIPO", title="8 — Theta ATM × 100")

fig9 = line(df_atm, "DT_VENCIMENTO", df_atm["RHO"] * 100,
            color="TIPO", title="9 — Rho ATM × 100")

fig10 = line(df_atm[df_atm["SG_TIPOOPC"] == "V"], "DT_VENCIMENTO", "VANNA",
             title="10 — Vanna ATM (Puts)")

fig11 = line(df_atm[df_atm["SG_TIPOOPC"] == "V"], "DT_VENCIMENTO", "VOLGA",
             title="11 — Volga ATM (Puts)")

fig12 = line(df_atm[df_atm["SG_TIPOOPC"] == "V"], "DT_VENCIMENTO", "CHARM",
             title="12 — Charm ATM (Puts)")

figs = [fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, fig12]

# Render in 2-column grid
pairs = [figs[i:i+2] for i in range(0, len(figs), 2)]
for pair in pairs:
    cols = st.columns(2)
    for col, fig in zip(cols, pair):
        col.plotly_chart(fig, use_container_width=True)
