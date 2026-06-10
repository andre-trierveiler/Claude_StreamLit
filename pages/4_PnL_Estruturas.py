import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.data import load_data
from utils.colors import PALETTE

st.set_page_config(page_title="P&L de Estruturas", layout="wide")
st.title("P&L de Estruturas ao Vencimento")

df = load_data()

vctos = sorted(df["DT_VENCIMENTO"].unique())
vcto_labels = {v: v.strftime("%d/%m/%Y") for v in vctos}

N_ESTRUTURAS = 8
N_PONTAS = 4

estruturas = []

st.subheader("Definição de Estruturas")

for i in range(N_ESTRUTURAS):
    with st.expander(f"Estrutura {i + 1}", expanded=(i == 0)):
        ativa = st.checkbox("Ativa", key=f"ativa_{i}", value=(i == 0))
        if not ativa:
            estruturas.append(None)
            continue

        c1, c2, c3 = st.columns([2, 2, 1])
        with c1:
            vcto = st.selectbox(
                "Vencimento", vctos, format_func=lambda v: vcto_labels[v],
                key=f"vcto_{i}",
            )
        with c2:
            tipo_opc = st.radio("Tipo", ["Call", "Put"], horizontal=True, key=f"tipo_{i}")
        sg_tipo = "C" if tipo_opc == "Call" else "V"

        # Strike ATM: strike cuja MONEYNESS_MTM_ABS é mínima para o vencimento/tipo
        df_vcto_tipo = df[
            (df["DT_VENCIMENTO"] == vcto) & (df["SG_TIPOOPC"] == sg_tipo)
        ].sort_values("VL_PRECO_EXERC")

        atm_row = df_vcto_tipo.loc[df_vcto_tipo["MONEYNESS_MTM_ABS"].idxmin()] if not df_vcto_tipo.empty else None
        if atm_row is not None:
            with c3:
                st.metric(
                    "Strike ATM",
                    f"{int(atm_row['VL_PRECO_EXERC']):,}",
                    help=f"STRIKE_TX: {atm_row['STRIKE_TX']:.3f}% | TAXA_DI: {atm_row['TAXA_DI']:.3f}%",
                )

        strikes_disp = sorted(df_vcto_tipo["VL_PRECO_EXERC"].unique())

        pontas = []
        cols_pontas = st.columns(N_PONTAS)
        for j in range(N_PONTAS):
            with cols_pontas[j]:
                st.markdown(f"**Ponta {j + 1}**")
                if strikes_disp:
                    k = st.selectbox(f"Strike", strikes_disp, key=f"k_{i}_{j}")
                else:
                    k = st.number_input(f"Strike", value=0, key=f"k_{i}_{j}")
                qtd = st.number_input(
                    "Qtde (+ compra / − venda)", value=0, step=100,
                    key=f"q_{i}_{j}",
                )
                if qtd != 0:
                    pontas.append({"strike": k, "qtd": qtd})

        estruturas.append({
            "idx": i,
            "nome": f"Estrutura {i + 1}",
            "vcto": vcto,
            "tipo": tipo_opc,
            "sg_tipo": sg_tipo,
            "pontas": pontas,
        })

# --- Cálculo de P&L ---
estruturas_ativas = [e for e in estruturas if e is not None and e["pontas"]]

if not estruturas_ativas:
    st.info("Configure e ative pelo menos uma estrutura com pontas definidas.")
    st.stop()

vctos_usados = list({e["vcto"] for e in estruturas_ativas})

st.subheader("P&L ao Vencimento")

for vcto in sorted(vctos_usados):
    ests_vcto = [e for e in estruturas_ativas if e["vcto"] == vcto]
    df_vcto_all = df[df["DT_VENCIMENTO"] == vcto]

    if df_vcto_all.empty:
        continue

    strikes_vcto = sorted(df_vcto_all["VL_PRECO_EXERC"].unique())
    s_min = min(strikes_vcto) - 600
    s_max = max(strikes_vcto) + 600
    S_range = np.arange(s_min, s_max + 1, 100)

    taxa_di = df_vcto_all["TAXA_DI"].iloc[0]
    cdi = df_vcto_all["CDI"].iloc[0] if "CDI" in df_vcto_all.columns else None

    strike_to_tx = (
        df_vcto_all[["VL_PRECO_EXERC", "STRIKE_TX"]]
        .drop_duplicates("VL_PRECO_EXERC")
        .set_index("VL_PRECO_EXERC")["STRIKE_TX"]
    )

    fig = go.Figure()
    pnl_agregado = np.zeros(len(S_range))

    for e in ests_vcto:
        pnl = np.zeros(len(S_range))
        for ponta in e["pontas"]:
            K = ponta["strike"]
            qtd = ponta["qtd"]
            row_match = df_vcto_all[
                (df_vcto_all["VL_PRECO_EXERC"] == K) &
                (df_vcto_all["SG_TIPOOPC"] == e["sg_tipo"])
            ]
            if row_match.empty:
                continue
            preco_mkt = row_match["VL_PRECO"].iloc[0]
            for idx_s, S in enumerate(S_range):
                if e["sg_tipo"] == "C":
                    payoff = max(S - K, 0)
                else:
                    payoff = max(K - S, 0)
                pnl[idx_s] += qtd * (payoff - preco_mkt)

        pnl_agregado += pnl

        x_taxa = np.interp(S_range, sorted(strike_to_tx.index), [strike_to_tx.get(k, np.nan) for k in sorted(strike_to_tx.index)])

        fig.add_trace(go.Scatter(
            x=x_taxa, y=pnl,
            mode="lines", name=e["nome"],
            hovertemplate=f"{e['nome']}<br>STRIKE_TX: %{{x:.3f}}<br>PnL: R$ %{{y:,.0f}}<extra></extra>",
        ))

    x_taxa_agg = np.interp(S_range, sorted(strike_to_tx.index), [strike_to_tx.get(k, np.nan) for k in sorted(strike_to_tx.index)])
    fig.add_trace(go.Scatter(
        x=x_taxa_agg, y=pnl_agregado,
        mode="lines", name="P&L Agregado",
        line=dict(width=3, color=PALETTE["agregado"]),
        hovertemplate="Agregado<br>STRIKE_TX: %{x:.3f}<br>PnL: R$ %{y:,.0f}<extra></extra>",
    ))

    fig.add_vline(x=taxa_di, line_dash="dash", line_color=PALETTE["taxa_di"],
                  annotation_text="TAXA_DI", annotation_position="top left")
    if cdi is not None:
        fig.add_vline(x=cdi, line_dash="dot", line_color=PALETTE["cdi"],
                      annotation_text="CDI", annotation_position="top right")

    fig.add_hline(y=0, line_dash="solid", line_color=PALETTE["neutro"], line_width=1)

    fig.update_layout(
        title=f"P&L — Vencimento {vcto.strftime('%d/%m/%Y')}",
        xaxis_title="STRIKE_TX (% a.a.)",
        yaxis_title="P&L (R$)",
        template="plotly_white",
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

# --- Tabela de Gregas ---
st.subheader("Resumo de Gregas por Estrutura")

rows = []
for e in estruturas_ativas:
    custo_total = 0.0
    delta_total = 0.0
    gamma_total = 0.0
    vega_total = 0.0
    theta_total = 0.0
    rho_total = 0.0

    for ponta in e["pontas"]:
        K = ponta["strike"]
        qtd = ponta["qtd"]
        row_match = df[
            (df["DT_VENCIMENTO"] == e["vcto"]) &
            (df["VL_PRECO_EXERC"] == K) &
            (df["SG_TIPOOPC"] == e["sg_tipo"])
        ]
        if row_match.empty:
            continue
        r = row_match.iloc[0]
        custo_total += qtd * r["VL_PRECO"]
        delta_total += qtd * (r["DELTA"] if pd.notna(r["DELTA"]) else 0)
        gamma_total += qtd * (r["GAMMA"] if pd.notna(r["GAMMA"]) else 0)
        vega_total += qtd * (r["VEGA"] if pd.notna(r["VEGA"]) else 0)
        theta_total += qtd * (r["THETA"] if pd.notna(r["THETA"]) else 0)
        rho_total += qtd * (r["RHO"] if pd.notna(r["RHO"]) else 0)

    rows.append({
        "Estrutura": e["nome"],
        "Vencimento": e["vcto"].strftime("%d/%m/%Y"),
        "Tipo": e["tipo"],
        "Custo Total": custo_total,
        "Delta": delta_total,
        "Gamma": gamma_total,
        "Vega": vega_total,
        "Theta": theta_total,
        "Rho": rho_total,
    })

if rows:
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
