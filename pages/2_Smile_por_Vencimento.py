import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.data import load_data
from utils.colors import PALETTE

st.set_page_config(page_title="Smile por Vencimento", layout="wide")
st.title("Smile por Vencimento")

df = load_data()

COLOR_MAP = {"Call": PALETTE["call"], "Put": PALETTE["put"]}

vctos = sorted(df["DT_VENCIMENTO"].unique())
vcto_labels = {v: v.strftime("%d/%m/%Y") for v in vctos}

col1, col2, col3 = st.columns([2, 2, 2])
with col1:
    vcto_sel = st.selectbox(
        "Vencimento",
        options=vctos,
        format_func=lambda v: vcto_labels[v],
    )
with col2:
    eixo_x_label = st.radio(
        "Eixo X",
        ["Moneyness", "Moneyness em BPS", "Strike em Taxa (STRIKE_TX)"],
    )
with col3:
    bps_limit = st.slider("Filtro BPS (abs)", 0, 500, 350)

EIXO_MAP = {
    "Moneyness": "MONEYNESS",
    "Moneyness em BPS": "MONEYNESS_BPS",
    "Strike em Taxa (STRIKE_TX)": "STRIKE_TX",
}
eixo_x_col = EIXO_MAP[eixo_x_label]

df_vcto = df[
    (df["DT_VENCIMENTO"] == vcto_sel) &
    (df["MONEYNESS_BPS"].abs() <= bps_limit)
].sort_values(eixo_x_col)

if df_vcto.empty:
    st.warning("Nenhum dado para este filtro.")
    st.stop()

taxa_di = df_vcto["TAXA_DI"].iloc[0]
cdi = df_vcto["CDI"].iloc[0] if "CDI" in df_vcto.columns else None

HOVER = {"STRIKE_TX": ":.3f", "VL_PRECO_EXERC": ":,.0f", "MONEYNESS_BPS": True, "DU": True}

def add_ref_lines(fig, eixo_x_col, taxa_di, cdi):
    if eixo_x_col == "STRIKE_TX":
        fig.add_vline(x=taxa_di, line_dash="dash", line_color=PALETTE["taxa_di"],
                      annotation_text="TAXA_DI", annotation_position="top left")
        if cdi is not None:
            fig.add_vline(x=cdi, line_dash="dot", line_color=PALETTE["cdi"],
                          annotation_text="CDI", annotation_position="top right")
    return fig

def make_smile_fig(y_col, title, y_label=None):
    fig = px.line(
        df_vcto, x=eixo_x_col, y=y_col, color="TIPO",
        title=title, markers=True,
        color_discrete_map=COLOR_MAP,
        template="plotly_white",
        hover_data=HOVER,
        labels={y_col: y_label or y_col, eixo_x_col: eixo_x_label},
    )
    fig.update_traces(marker=dict(size=5))
    add_ref_lines(fig, eixo_x_col, taxa_di, cdi)
    return fig

vol_y = df_vcto["VOL_IMPLICITA"] * 100
df_vcto = df_vcto.copy()
df_vcto["IV_%"] = vol_y

figs = [
    make_smile_fig("IV_%", "1 — Vol Implícita (%)", "IV (% a.a.)"),
    make_smile_fig("DELTA", "2 — Delta"),
    make_smile_fig("GAMMA", "3 — Gamma"),
    make_smile_fig("VEGA", "4 — Vega"),
    make_smile_fig("THETA", "5 — Theta"),
    make_smile_fig("RHO", "6 — Rho"),
    make_smile_fig("VANNA", "7 — Vanna"),
    make_smile_fig("VOLGA", "8 — Volga"),
    make_smile_fig("CHARM", "9 — Charm"),
]

pairs = [figs[i:i+2] for i in range(0, len(figs), 2)]
for pair in pairs:
    cols = st.columns(2)
    for col, fig in zip(cols, pair):
        col.plotly_chart(fig, use_container_width=True)
