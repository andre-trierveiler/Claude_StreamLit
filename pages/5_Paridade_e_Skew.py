import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
from scipy.stats import linregress
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.data import load_data
from utils.colors import PALETTE

st.set_page_config(page_title="Paridade e Skew", layout="wide")
st.title("Paridade Put-Call e Skew de Volatilidade")

df = load_data()
vctos = sorted(df["DT_VENCIMENTO"].unique())
vcto_labels = {v: v.strftime("%d/%m/%Y") for v in vctos}

# =====================================================================
# SEÇÃO 1 — PARIDADE PUT-CALL
# =====================================================================
st.header("1 — Paridade Put-Call")
st.markdown("Fórmula: **C − P = e⁻ʳᵀ(F − K)** (Black-76)")

vcto_pcp = st.selectbox(
    "Vencimento", vctos, format_func=lambda v: vcto_labels[v], key="pcp_vcto"
)

sub = df[df["DT_VENCIMENTO"] == vcto_pcp].copy()
calls = sub[sub["SG_TIPOOPC"] == "C"][["VL_PRECO_EXERC", "VL_PRECO", "F", "R_CONT", "DU", "TAXA_DI"]].rename(
    columns={"VL_PRECO": "C"}
)
puts = sub[sub["SG_TIPOOPC"] == "V"][["VL_PRECO_EXERC", "VL_PRECO"]].rename(
    columns={"VL_PRECO": "P"}
)
df_pcp = calls.merge(puts, on="VL_PRECO_EXERC", how="inner").dropna()

if df_pcp.empty:
    st.warning("Nenhum par call/put no mesmo strike.")
else:
    r = df_pcp["R_CONT"].iloc[0]
    T = df_pcp["DU"].iloc[0] / 252
    F = df_pcp["F"].iloc[0]
    taxa_di = df_pcp["TAXA_DI"].iloc[0]
    disc = np.exp(-r * T)

    df_pcp["C_menos_P"] = df_pcp["C"] - df_pcp["P"]
    df_pcp["teorico"] = disc * (F - df_pcp["VL_PRECO_EXERC"])
    df_pcp["desvio_abs"] = df_pcp["C_menos_P"] - df_pcp["teorico"]
    df_pcp["desvio_pct"] = df_pcp["desvio_abs"] / df_pcp["C"] * 100

    fig_pcp = go.Figure()

    fig_pcp.add_trace(go.Scatter(
        x=df_pcp["VL_PRECO_EXERC"], y=df_pcp["C_menos_P"],
        mode="lines+markers", name="C − P mercado",
        line=dict(color=PALETTE["call"]), marker=dict(size=6),
    ))
    fig_pcp.add_trace(go.Scatter(
        x=df_pcp["VL_PRECO_EXERC"], y=df_pcp["teorico"],
        mode="lines+markers", name="e⁻ʳᵀ(F−K) teórico",
        line=dict(color=PALETTE["put"], dash="dash"), marker=dict(size=6),
    ))
    fig_pcp.add_vline(x=taxa_di * 1e5, line_dash="dot", line_color="#000000",
                      annotation_text="TAXA_DI")
    fig_pcp.update_layout(
        title="C − P: Mercado vs Teórico (R$)",
        xaxis_title="Strike (preço)", yaxis_title="R$",
        template="plotly_white",
    )

    bar_colors = ["#D85A30" if d > 0 else "#378ADD" for d in df_pcp["desvio_abs"]]
    fig_dev_abs = go.Figure(go.Bar(
        x=df_pcp["VL_PRECO_EXERC"], y=df_pcp["desvio_abs"],
        marker_color=bar_colors, name="Desvio absoluto",
    ))
    fig_dev_abs.update_layout(
        title="Desvio Absoluto (R$) — vermelho: call cara, azul: put cara",
        xaxis_title="Strike (preço)", yaxis_title="R$", template="plotly_white",
    )

    bar_colors_pct = ["#D85A30" if d > 0 else "#378ADD" for d in df_pcp["desvio_pct"]]
    fig_dev_pct = go.Figure(go.Bar(
        x=df_pcp["VL_PRECO_EXERC"], y=df_pcp["desvio_pct"],
        marker_color=bar_colors_pct, name="Desvio relativo",
    ))
    fig_dev_pct.update_layout(
        title="Desvio Relativo (% do prêmio call)",
        xaxis_title="Strike (preço)", yaxis_title="%", template="plotly_white",
    )

    c1, c2, c3 = st.columns(3)
    c1.plotly_chart(fig_pcp, use_container_width=True)
    c2.plotly_chart(fig_dev_abs, use_container_width=True)
    c3.plotly_chart(fig_dev_pct, use_container_width=True)

    st.markdown("**Resumo por vencimento:**")
    resumo_rows = []
    for vcto in vctos:
        s = df[df["DT_VENCIMENTO"] == vcto]
        c_ = s[s["SG_TIPOOPC"] == "C"][["VL_PRECO_EXERC", "VL_PRECO", "F", "R_CONT", "DU"]].rename(columns={"VL_PRECO": "C"})
        p_ = s[s["SG_TIPOOPC"] == "V"][["VL_PRECO_EXERC", "VL_PRECO"]].rename(columns={"VL_PRECO": "P"})
        dp = c_.merge(p_, on="VL_PRECO_EXERC", how="inner").dropna()
        if dp.empty:
            continue
        r_ = dp["R_CONT"].iloc[0]; T_ = dp["DU"].iloc[0] / 252; F_ = dp["F"].iloc[0]
        dp["cm"] = dp["C"] - dp["P"]
        dp["te"] = np.exp(-r_ * T_) * (F_ - dp["VL_PRECO_EXERC"])
        dp["dev"] = dp["cm"] - dp["te"]
        resumo_rows.append({
            "Vcto": vcto.strftime("%d/%m/%Y"),
            "N pares": len(dp),
            "Desvio médio (R$)": round(dp["dev"].mean(), 4),
            "Desvio máx (R$)": round(dp["dev"].abs().max(), 4),
            "Desvio médio (%)": round((dp["dev"] / dp["C"] * 100).mean(), 2),
        })
    if resumo_rows:
        st.dataframe(pd.DataFrame(resumo_rows), use_container_width=True)

# =====================================================================
# SEÇÃO 2 — SKEW DE VOLATILIDADE
# =====================================================================
st.header("2 — Skew de Volatilidade")

col1, col2 = st.columns([2, 2])
with col1:
    vcto_skew = st.selectbox(
        "Vencimento", vctos, format_func=lambda v: vcto_labels[v], key="skew_vcto"
    )
with col2:
    wing_otm = st.slider("wing_otm (distância das asas)", 0.01, 0.20, 0.05, 0.01)

sub_sk = df[df["DT_VENCIMENTO"] == vcto_skew].copy()
sub_sk = sub_sk[sub_sk["VOL_IMPLICITA"].notna()]

if sub_sk.empty:
    st.warning("Sem dados de vol implícita para este vencimento.")
    st.stop()

F_sk = sub_sk["F"].iloc[0]
taxa_di_sk = sub_sk["TAXA_DI"].iloc[0]
sub_sk["moneyness_rel"] = (sub_sk["VL_PRECO_EXERC"] - F_sk) / F_sk
sub_sk["IV_PCT"] = sub_sk["VOL_IMPLICITA"] * 100

atm_idx = sub_sk["moneyness_rel"].abs().idxmin()
iv_atm = sub_sk.loc[atm_idx, "VOL_IMPLICITA"]

puts_otm = sub_sk[(sub_sk["SG_TIPOOPC"] == "V") & (sub_sk["moneyness_rel"] < -wing_otm * 0.5)]
calls_otm = sub_sk[(sub_sk["SG_TIPOOPC"] == "C") & (sub_sk["moneyness_rel"] > wing_otm * 0.5)]

iv_put_wing = (
    puts_otm.loc[puts_otm["moneyness_rel"].abs().idxmin(), "VOL_IMPLICITA"]
    if not puts_otm.empty else np.nan
)
iv_call_wing = (
    calls_otm.loc[calls_otm["moneyness_rel"].abs().idxmin(), "VOL_IMPLICITA"]
    if not calls_otm.empty else np.nan
)
risk_reversal = iv_put_wing - iv_call_wing if not (np.isnan(iv_put_wing) or np.isnan(iv_call_wing)) else np.nan
butterfly = (iv_put_wing + iv_call_wing) / 2 - iv_atm if not (np.isnan(iv_put_wing) or np.isnan(iv_call_wing)) else np.nan

# Smile plot
fig_smile = go.Figure()
for sg, color, name in [("C", PALETTE["call"], "Call"), ("V", PALETTE["put"], "Put")]:
    s = sub_sk[sub_sk["SG_TIPOOPC"] == sg].sort_values("moneyness_rel")
    fig_smile.add_trace(go.Scatter(
        x=s["moneyness_rel"] * 100, y=s["IV_PCT"],
        mode="lines+markers", name=name,
        line=dict(color=color), marker=dict(size=5),
    ))
fig_smile.add_vline(x=0, line_dash="dash", line_color=PALETTE["atm"], annotation_text="ATM")
annotations_text = (
    f"IV ATM: {iv_atm*100:.2f}%<br>"
    f"RR (P−C): {risk_reversal*100:.2f}%" if not np.isnan(risk_reversal) else "RR: N/A"
)
if not np.isnan(butterfly):
    annotations_text += f"<br>Butterfly: {butterfly*100:.2f}%"
fig_smile.add_annotation(
    text=annotations_text, showarrow=False,
    xref="paper", yref="paper", x=0.02, y=0.98,
    align="left", bgcolor="white", bordercolor=PALETTE["neutro"],
)
fig_smile.update_layout(
    title=f"Smile — {vcto_skew.strftime('%d/%m/%Y')}",
    xaxis_title="Moneyness (%)", yaxis_title="IV (% a.a.)",
    template="plotly_white",
)
st.plotly_chart(fig_smile, use_container_width=True)

# Term structure of RR and Butterfly
skew_rows = []
for vcto in vctos:
    s = df[df["DT_VENCIMENTO"] == vcto].copy()
    s = s[s["VOL_IMPLICITA"].notna()]
    if s.empty:
        continue
    F_ = s["F"].iloc[0]
    du_ = s["DU"].iloc[0]
    s["mn"] = (s["VL_PRECO_EXERC"] - F_) / F_
    atm_i = s["mn"].abs().idxmin()
    iv_a = s.loc[atm_i, "VOL_IMPLICITA"]
    p_otm = s[(s["SG_TIPOOPC"] == "V") & (s["mn"] < -wing_otm * 0.5)]
    c_otm = s[(s["SG_TIPOOPC"] == "C") & (s["mn"] > wing_otm * 0.5)]
    iv_p = p_otm.loc[p_otm["mn"].abs().idxmin(), "VOL_IMPLICITA"] if not p_otm.empty else np.nan
    iv_c = c_otm.loc[c_otm["mn"].abs().idxmin(), "VOL_IMPLICITA"] if not c_otm.empty else np.nan
    rr_ = iv_p - iv_c if not (np.isnan(iv_p) or np.isnan(iv_c)) else np.nan
    bf_ = (iv_p + iv_c) / 2 - iv_a if not (np.isnan(iv_p) or np.isnan(iv_c)) else np.nan

    # Slope calls / puts
    slope_c = slope_p = np.nan
    for sg, col_slope in [("C", "slope_c"), ("V", "slope_p")]:
        ss = s[s["SG_TIPOOPC"] == sg].dropna(subset=["mn", "VOL_IMPLICITA"])
        if len(ss) >= 3:
            res = linregress(ss["mn"], ss["VOL_IMPLICITA"])
            if sg == "C":
                slope_c = res.slope
            else:
                slope_p = res.slope

    skew_rows.append({
        "Vcto": vcto.strftime("%d/%m/%Y"),
        "DU": int(du_),
        "IV ATM": round(iv_a * 100, 3),
        "RR": round(rr_ * 100, 3) if not np.isnan(rr_) else np.nan,
        "Butterfly": round(bf_ * 100, 3) if not np.isnan(bf_) else np.nan,
        "Slope Calls": round(slope_c, 4) if not np.isnan(slope_c) else np.nan,
        "Slope Puts": round(slope_p, 4) if not np.isnan(slope_p) else np.nan,
        "_DT": vcto,
    })

if skew_rows:
    df_skew = pd.DataFrame(skew_rows)
    df_skew_plot = df_skew.dropna(subset=["RR"])

    c1, c2 = st.columns(2)
    with c1:
        fig_rr = px.line(
            df_skew_plot, x="DU", y="RR", markers=True,
            title="Risk Reversal por Estrutura a Termo",
            labels={"DU": "DU", "RR": "RR (% a.a.)"},
            template="plotly_white",
        )
        fig_rr.update_traces(marker=dict(size=7), line=dict(color=PALETTE["put"]))
        st.plotly_chart(fig_rr, use_container_width=True)

    with c2:
        fig_bf = px.line(
            df_skew_plot.dropna(subset=["Butterfly"]), x="DU", y="Butterfly", markers=True,
            title="Butterfly por Estrutura a Termo",
            labels={"DU": "DU", "Butterfly": "Butterfly (% a.a.)"},
            template="plotly_white",
        )
        fig_bf.update_traces(marker=dict(size=7), line=dict(color=PALETTE["call"]))
        st.plotly_chart(fig_bf, use_container_width=True)

    st.subheader("Tabela de Skew")
    st.dataframe(df_skew.drop(columns=["_DT"]), use_container_width=True)
