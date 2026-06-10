import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np

from utils.data import load_full_history
from utils.colors import PALETTE

st.set_page_config(page_title="Histórico de Estruturas", layout="wide")
st.title("Histórico de Prêmio de Estruturas")

# =============================================================================
# ESTRUTURAS FIXAS — definição hard-coded
# Cada estrutura é uma lista de pontas: {"tipo": "C"/"V", "vcto_idx": int, "bps": float, "qtd": int}
# vcto_idx: 0 = vencimento mais próximo, 1 = segundo, etc.
# bps: deslocamento em bps em relação à TAXA_DI (0 = ATM)
# qtd: +1 compra / -1 venda
# =============================================================================
ESTRUTURAS_FIXAS = [
    {
        "nome": "Call Spread ATM / +50bps (vcto 1)",
        "cor": PALETTE.get("call", "#1f77b4"),
        "pontas": [
            {"tipo": "C", "vcto_idx": 0, "bps": 0,   "qtd": +1},
            {"tipo": "C", "vcto_idx": 0, "bps": +50,  "qtd": -1},
        ],
    },
    {
        "nome": "Put Spread ATM / -50bps (vcto 1)",
        "cor": PALETTE.get("put", "#d62728"),
        "pontas": [
            {"tipo": "V", "vcto_idx": 0, "bps": 0,   "qtd": +1},
            {"tipo": "V", "vcto_idx": 0, "bps": -50,  "qtd": -1},
        ],
    },
    {
        "nome": "Straddle ATM (vcto 1)",
        "cor": PALETTE.get("atm", "#2ca02c"),
        "pontas": [
            {"tipo": "C", "vcto_idx": 0, "bps": 0, "qtd": +1},
            {"tipo": "V", "vcto_idx": 0, "bps": 0, "qtd": +1},
        ],
    },
    {
        "nome": "Put ATM vcto 2",
        "cor": PALETTE.get("cdi", "#ff7f0e"),
        "pontas": [
            {"tipo": "V", "vcto_idx": 1, "bps": 0, "qtd": +1},
        ],
    },
]


def _encontrar_strike(sub_dia_vcto_tipo: pd.DataFrame, taxa_di: float, bps_alvo: float) -> float | None:
    """Retorna o VL_PRECO_EXERC cujo STRIKE_TX está mais próximo de taxa_di + bps_alvo/100."""
    taxa_alvo = taxa_di + bps_alvo / 100
    if sub_dia_vcto_tipo.empty:
        return None
    idx = (sub_dia_vcto_tipo["STRIKE_TX"] - taxa_alvo).abs().idxmin()
    return sub_dia_vcto_tipo.loc[idx, "VL_PRECO_EXERC"]


@st.cache_data
def calcular_historico_estruturas(estruturas: list) -> dict[str, pd.DataFrame]:
    """
    Para cada estrutura, percorre todas as datas do histórico e calcula
    o prêmio líquido da estrutura (soma de qtd * VL_PRECO de cada ponta).
    """
    df_hist = load_full_history()
    datas = sorted(df_hist["DT"].unique())
    resultados = {e["nome"]: [] for e in estruturas}

    for dt in datas:
        df_dia = df_hist[df_hist["DT"] == dt]
        vctos_dia = sorted(df_dia["DT_VENCIMENTO"].unique())
        taxa_di_ref = df_dia["TAXA_DI"].iloc[0]

        for est in estruturas:
            premio_total = 0.0
            ok = True
            for ponta in est["pontas"]:
                vi = ponta["vcto_idx"]
                if vi >= len(vctos_dia):
                    ok = False
                    break
                vcto = vctos_dia[vi]
                sub = df_dia[
                    (df_dia["DT_VENCIMENTO"] == vcto) &
                    (df_dia["SG_TIPOOPC"] == ponta["tipo"])
                ]
                strike = _encontrar_strike(sub, taxa_di_ref, ponta["bps"])
                if strike is None:
                    ok = False
                    break
                row = sub[sub["VL_PRECO_EXERC"] == strike]
                if row.empty:
                    ok = False
                    break
                preco = row["VL_PRECO"].iloc[0]
                if preco <= 0:
                    ok = False
                    break
                premio_total += ponta["qtd"] * preco

            if ok:
                resultados[est["nome"]].append({"DT": dt, "PREMIO": premio_total, "TAXA_DI": taxa_di_ref})

    return {nome: pd.DataFrame(rows) for nome, rows in resultados.items()}


with st.spinner("Calculando histórico de prêmios..."):
    historicos = calcular_historico_estruturas(ESTRUTURAS_FIXAS)

# =============================================================================
# RENDERIZAÇÃO — 1 gráfico por estrutura (2 colunas)
# =============================================================================
st.subheader("Evolução temporal do prêmio por estrutura")

pares = [ESTRUTURAS_FIXAS[i:i+2] for i in range(0, len(ESTRUTURAS_FIXAS), 2)]

for par in pares:
    cols = st.columns(2)
    for col, est in zip(cols, par):
        df_plot = historicos[est["nome"]]
        with col:
            if df_plot.empty:
                st.warning(f"{est['nome']}: sem dados suficientes.")
                continue

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df_plot["DT"],
                y=df_plot["PREMIO"],
                mode="lines+markers",
                name="Prêmio",
                line=dict(color=est["cor"], width=2),
                marker=dict(size=4),
                hovertemplate="%{x|%d/%m/%Y}<br>Prêmio: R$ %{y:,.2f}<extra></extra>",
            ))
            fig.update_layout(
                title=est["nome"],
                xaxis_title="Data",
                yaxis_title="Prêmio líquido (R$)",
                template="plotly_white",
                height=320,
            )
            st.plotly_chart(fig, use_container_width=True)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Atual",  f"R$ {df_plot['PREMIO'].iloc[-1]:,.0f}")
            c2.metric("Mín",    f"R$ {df_plot['PREMIO'].min():,.0f}")
            c3.metric("Máx",    f"R$ {df_plot['PREMIO'].max():,.0f}")
            c4.metric("Média",  f"R$ {df_plot['PREMIO'].mean():,.0f}")

# =============================================================================
# GRÁFICO COMPARATIVO (todas as estruturas normalizadas)
# =============================================================================
st.subheader("Comparativo normalizado (base 100 na primeira data)")

fig_comp = go.Figure()
for est in ESTRUTURAS_FIXAS:
    df_plot = historicos[est["nome"]]
    if df_plot.empty or len(df_plot) < 2:
        continue
    base = df_plot["PREMIO"].iloc[0]
    if base == 0:
        continue
    fig_comp.add_trace(go.Scatter(
        x=df_plot["DT"],
        y=(df_plot["PREMIO"] / base) * 100,
        mode="lines",
        name=est["nome"],
        line=dict(color=est["cor"], width=2),
        hovertemplate="%{x|%d/%m/%Y}<br>Índice: %{y:.1f}<extra></extra>",
    ))

fig_comp.add_hline(y=100, line_dash="dot", line_color=PALETTE.get("neutro", "#888"),
                   annotation_text="Base 100")
fig_comp.update_layout(
    xaxis_title="Data",
    yaxis_title="Prêmio normalizado (base 100)",
    template="plotly_white",
    height=400,
    legend=dict(orientation="h", x=0.5, y=-0.15, xanchor="center"),
)
st.plotly_chart(fig_comp, use_container_width=True)

# =============================================================================
# TABELA DE DADOS
# =============================================================================
with st.expander("Ver dados brutos"):
    for est in ESTRUTURAS_FIXAS:
        df_plot = historicos[est["nome"]]
        if df_plot.empty:
            continue
        st.markdown(f"**{est['nome']}**")
        st.dataframe(
            df_plot.assign(DT=df_plot["DT"].dt.strftime("%d/%m/%Y"))
                   .rename(columns={"DT": "Data", "PREMIO": "Prêmio (R$)", "TAXA_DI": "Taxa DI (%)"})
                   .sort_values("Data", ascending=False)
                   .reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )
