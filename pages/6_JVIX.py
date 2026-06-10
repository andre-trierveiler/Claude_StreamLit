import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

from utils.data import load_data, load_full_history
from utils.jvix import (
    preparar_df_valido,
    calcular_jvix,
    jvix_term_structure,
    calcular_jvix_decomposto,
    jvix_decomposicao_termo,
    calcular_jvix_historico,
)
from utils.colors import PALETTE

st.set_page_config(page_title="JVIX", layout="wide")
st.title("JVIX — Índice de Volatilidade Esperada de Juros")

df_raw = load_data()
df_valido = preparar_df_valido(df_raw)

vctos = sorted(df_valido['DT_VENCIMENTO'].unique())
vcto_labels = {v: v.strftime('%d/%m/%Y') for v in vctos}

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Parâmetros JVIX")

    target_dias = st.slider("Horizonte (DUs)", 5, 126, 21, 1)

    opcoes_vcto = ["Automático"] + [vcto_labels[v] for v in vctos]
    label_to_vcto = {vcto_labels[v]: v for v in vctos}

    sel_proximo  = st.selectbox("Vencimento próximo",  opcoes_vcto, index=0)
    sel_seguinte = st.selectbox("Vencimento seguinte", opcoes_vcto, index=0)

vcto_proximo  = None if sel_proximo  == "Automático" else label_to_vcto[sel_proximo]
vcto_seguinte = None if sel_seguinte == "Automático" else label_to_vcto[sel_seguinte]

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["JVIX Pontual", "Estrutura a Termo", "Decomposição", "Histórico JVIX"])


# =============================================================================
# TAB 1 — JVIX PONTUAL
# =============================================================================
with tab1:
    st.subheader("JVIX Pontual")

    if vcto_proximo is not None and vcto_seguinte is not None and vcto_proximo == vcto_seguinte:
        st.error("Selecione dois vencimentos distintos.")
        st.stop()

    with st.spinner("Calculando JVIX..."):
        res = calcular_jvix(df_valido, vcto_proximo, vcto_seguinte, target_dias)

    if res is None:
        st.error("Não foi possível calcular o JVIX. Verifique os dados e parâmetros.")
        st.stop()

    # Métricas
    c1, c2, c3 = st.columns(3)
    c1.metric("JVIX", f"{res['jvix']:.2f}% a.a.")
    c2.metric("σ² Vcto Próximo",   f"{res['sigma2_1'] * 100:.4f}%")
    c3.metric("σ² Vcto Seguinte",  f"{res['sigma2_2'] * 100:.4f}%")

    # Tabela de parâmetros
    st.markdown("**Parâmetros utilizados**")
    params_df = pd.DataFrame([
        {"Vencimento": "Próximo",  "Data": res['vcto1'].strftime('%d/%m/%Y'), "DU": res['du1'], "Peso": f"{res['w1']:.4f}"},
        {"Vencimento": "Seguinte", "Data": res['vcto2'].strftime('%d/%m/%Y'), "DU": res['du2'], "Peso": f"{res['w2']:.4f}"},
        {"Vencimento": "Horizonte alvo", "Data": "—", "DU": target_dias, "Peso": "—"},
    ])
    st.dataframe(params_df, use_container_width=True, hide_index=True)

    # Gráfico: contribuição por strike (cadeia do vcto próximo)
    chain = res['chain1']
    if not chain.empty and 'contrib' in chain.columns:
        cor_map = {'asa_esq': PALETTE['put'], 'atm': PALETTE['atm'], 'asa_dir': PALETTE['call']}
        nome_map = {'asa_esq': 'Asa esq (alta juros)', 'atm': 'ATM', 'asa_dir': 'Asa dir (queda juros)'}

        fig_chain = go.Figure()
        for lado in ['asa_esq', 'atm', 'asa_dir']:
            g = chain[chain['lado'] == lado]
            if g.empty:
                continue
            fig_chain.add_trace(go.Bar(
                x=g['taxa_strike'],
                y=g['contrib'] * 100,
                name=nome_map[lado],
                marker_color=cor_map[lado],
                hovertemplate='Taxa: %{x:.3f}%<br>Contrib: %{y:.6f}<extra></extra>',
            ))

        fig_chain.add_vline(
            x=res['taxa_di1'], line_dash='dash', line_color=PALETTE['taxa_di'],
            annotation_text='TAXA_DI', annotation_position='top left',
        )
        fig_chain.update_layout(
            title=f"Contribuição por Strike — Vcto {res['vcto1'].strftime('%d/%m/%Y')} ({res['du1']} DUs)",
            xaxis_title='Taxa implícita (%)',
            yaxis_title='Contribuição σ² (×100)',
            barmode='relative',
            template='plotly_white',
            height=400,
        )
        st.plotly_chart(fig_chain, use_container_width=True)


# =============================================================================
# TAB 2 — ESTRUTURA A TERMO
# =============================================================================
with tab2:
    st.subheader("Estrutura a Termo do JVIX")

    with st.spinner("Calculando estrutura a termo..."):
        df_ts = jvix_term_structure(df_valido)

    if df_ts.empty:
        st.warning("Sem dados para estrutura a termo.")
    else:
        # IV ATM do vencimento mais próximo (referência)
        vcto_mais_proximo = df_ts.sort_values('du').iloc[0]['vcto']
        sub_atm = df_valido[df_valido['DT_VENCIMENTO'] == vcto_mais_proximo]
        iv_atm_ref = None
        if not sub_atm.empty and 'VOL_IMPLICITA' in sub_atm.columns:
            atm_idx = sub_atm['moneyness'].abs().idxmin()
            iv_atm_ref = sub_atm.loc[atm_idx, 'VOL_IMPLICITA'] * 100

        c1, c2 = st.columns(2)

        # Gráfico 1 — JVIX por vencimento
        with c1:
            fig_ts = go.Figure()
            fig_ts.add_trace(go.Scatter(
                x=df_ts['du'], y=df_ts['jvix'],
                mode='markers+lines+text',
                marker=dict(size=8, color=PALETTE['call']),
                line=dict(color=PALETTE['call'], width=2),
                text=df_ts['vcto'].dt.strftime('%b/%y'),
                textposition='top center',
                hovertemplate='%{text}<br>DU: %{x}<br>JVIX: %{y:.2f}%<extra></extra>',
                name='JVIX',
            ))
            if iv_atm_ref is not None:
                fig_ts.add_hline(
                    y=iv_atm_ref, line_dash='dot', line_color=PALETTE['neutro'],
                    annotation_text=f'IV ATM vcto próximo ({iv_atm_ref:.2f}%)',
                    annotation_position='bottom right',
                )
            fig_ts.update_layout(
                title='JVIX por Vencimento (% a.a.)',
                xaxis_title='DU',
                yaxis_title='JVIX (% a.a.)',
                yaxis=dict(ticksuffix='%'),
                template='plotly_white',
                height=380,
            )
            st.plotly_chart(fig_ts, use_container_width=True)

        # Gráfico 2 — Variância acumulada
        with c2:
            df_ts['var_acum'] = df_ts['sigma2'] * df_ts['du'] / 252
            fig_var = go.Figure(go.Bar(
                x=df_ts['du'],
                y=df_ts['var_acum'],
                marker_color=PALETTE['put'],
                text=df_ts['vcto'].dt.strftime('%b/%y'),
                hovertemplate='%{text}<br>DU: %{x}<br>Var acum: %{y:.6f}<extra></extra>',
            ))
            fig_var.update_layout(
                title='Variância Acumulada (σ² × T)',
                xaxis_title='DU',
                yaxis_title='σ² × T',
                template='plotly_white',
                height=380,
            )
            st.plotly_chart(fig_var, use_container_width=True)

        # Tabela resumo
        st.markdown("**Tabela resumo**")
        df_show = df_ts.copy()
        df_show['vcto'] = df_show['vcto'].dt.strftime('%d/%m/%Y')
        df_show['jvix'] = df_show['jvix'].round(3)
        df_show['TAXA_DI'] = df_show['TAXA_DI'].round(3)
        st.dataframe(
            df_show[['vcto', 'du', 'TAXA_DI', 'jvix', 'n_strikes']].rename(columns={
                'vcto': 'Vcto', 'du': 'DU', 'jvix': 'JVIX (%)', 'n_strikes': 'N Strikes',
            }),
            use_container_width=True, hide_index=True,
        )


# =============================================================================
# TAB 3 — DECOMPOSIÇÃO
# =============================================================================
with tab3:
    st.subheader("Decomposição do JVIX")

    vcto_dec = st.selectbox(
        "Vencimento", vctos, format_func=lambda v: vcto_labels[v], key='dec_vcto'
    )

    with st.spinner("Calculando decomposição..."):
        dec = calcular_jvix_decomposto(df_valido, vcto_dec, plot=False)

    # Métricas
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("JVIX Total",          f"{dec['jvix']:.2f}% a.a.")
    c2.metric("Vol ATM",              f"{dec['vol_atm']:.2f}%")
    c3.metric("Asa Esq (alta juros)", f"{dec['vol_esq']:.2f}%")
    c4.metric("Asa Dir (queda juros)",f"{dec['vol_dir']:.2f}%")

    if dec['contrib_skew'] > 0:
        st.info("▶ Asa direita domina — mercado precifica risco de QUEDA de juros")
    else:
        st.info("◀ Asa esquerda domina — mercado precifica risco de ALTA de juros")

    chain = dec['chain']
    taxa_di = dec['taxa_di']
    cor_map  = {'asa_esq': PALETTE['put'], 'atm': PALETTE['atm'], 'asa_dir': PALETTE['call']}
    nome_map = {'asa_esq': 'Asa esq (alta juros)', 'atm': 'ATM', 'asa_dir': 'Asa dir (queda juros)'}

    # Grid 2×2
    c1, c2 = st.columns(2)

    # Gráfico 1 — Contribuição por strike (barras)
    with c1:
        fig_bar = go.Figure()
        for lado in ['asa_esq', 'atm', 'asa_dir']:
            g = chain[chain['lado'] == lado]
            if g.empty:
                continue
            fig_bar.add_trace(go.Bar(
                x=g['taxa_strike'], y=g['contrib'] * 100,
                name=nome_map[lado], marker_color=cor_map[lado],
                hovertemplate='Taxa: %{x:.3f}%<br>Contrib: %{y:.6f}<extra></extra>',
            ))
        fig_bar.add_vline(x=taxa_di, line_dash='dash', line_color=PALETTE['taxa_di'],
                          annotation_text='TAXA_DI')
        fig_bar.update_layout(
            title='Contribuição por Strike (σ²)',
            xaxis_title='Taxa implícita (%)', yaxis_title='Contrib σ² (×100)',
            barmode='relative', template='plotly_white', height=350,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    # Gráfico 2 — Pizza
    with c2:
        contrib_atm = chain[chain['lado'] == 'atm']['contrib'].sum()
        contrib_esq = chain[chain['lado'] == 'asa_esq']['contrib'].sum()
        contrib_dir = chain[chain['lado'] == 'asa_dir']['contrib'].sum()
        fig_pie = go.Figure(go.Pie(
            labels=['ATM', 'Asa Esq', 'Asa Dir'],
            values=[contrib_atm, contrib_esq, contrib_dir],
            marker_colors=[PALETTE['atm'], PALETTE['put'], PALETTE['call']],
            textinfo='label+percent',
            hovertemplate='%{label}<br>σ²: %{value:.6f}<br>%{percent}<extra></extra>',
        ))
        fig_pie.update_layout(
            title='Decomposição do JVIX²',
            template='plotly_white', height=350,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    c3, c4 = st.columns(2)

    # Gráfico 3 — Contribuição acumulada
    with c3:
        chain_sorted   = chain.sort_values('VL_PRECO_EXERC')
        contrib_cumsum = chain_sorted['contrib'].cumsum() * 100
        fig_cum = go.Figure(go.Scatter(
            x=chain_sorted['taxa_strike'], y=contrib_cumsum,
            mode='lines+markers',
            line=dict(color=PALETTE['neutro'], width=2),
            marker=dict(size=4),
            fill='tozeroy',
            fillcolor='rgba(136,135,128,0.15)',
            hovertemplate='Taxa: %{x:.3f}%<br>Contrib acum: %{y:.6f}<extra></extra>',
        ))
        fig_cum.add_vline(x=taxa_di, line_dash='dash', line_color=PALETTE['taxa_di'],
                          annotation_text='TAXA_DI')
        fig_cum.update_layout(
            title='Contribuição Acumulada',
            xaxis_title='Taxa implícita (%)', yaxis_title='Contrib acum (×100)',
            template='plotly_white', height=350,
        )
        st.plotly_chart(fig_cum, use_container_width=True)

    # Gráfico 4 — Peso relativo normalizado
    with c4:
        contrib_norm = chain['contrib'] / chain['contrib'].sum() * 100
        fig_norm = go.Figure(go.Scatter(
            x=chain['taxa_strike'], y=contrib_norm,
            mode='lines+markers',
            line=dict(color=PALETTE['cdi'], width=2),
            marker=dict(size=6, color=[cor_map.get(l, PALETTE['neutro']) for l in chain['lado']]),
            fill='tozeroy',
            fillcolor='rgba(186,117,23,0.12)',
            hovertemplate='Taxa: %{x:.3f}%<br>Peso: %{y:.2f}%<extra></extra>',
        ))
        fig_norm.add_vline(x=taxa_di, line_dash='dash', line_color=PALETTE['taxa_di'],
                           annotation_text='TAXA_DI')
        fig_norm.update_layout(
            title='Peso Relativo por Strike',
            xaxis_title='Taxa implícita (%)', yaxis_title='Peso relativo (%)',
            yaxis=dict(ticksuffix='%'),
            template='plotly_white', height=350,
        )
        st.plotly_chart(fig_norm, use_container_width=True)

    # Estrutura a termo da decomposição
    st.subheader("Estrutura a Termo da Decomposição")

    with st.spinner("Calculando decomposição para todos os vencimentos..."):
        df_decomp = jvix_decomposicao_termo(df_valido)

    if not df_decomp.empty:
        fig_stack = go.Figure()
        fig_stack.add_trace(go.Bar(
            x=df_decomp['du'], y=df_decomp['share_atm'],
            name='ATM', marker_color=PALETTE['atm'],
            hovertemplate='DU: %{x}<br>ATM: %{y:.1f}%<extra></extra>',
        ))
        fig_stack.add_trace(go.Bar(
            x=df_decomp['du'], y=df_decomp['share_esq'],
            name='Asa Esq (alta juros)', marker_color=PALETTE['put'],
            hovertemplate='DU: %{x}<br>Asa−: %{y:.1f}%<extra></extra>',
        ))
        fig_stack.add_trace(go.Bar(
            x=df_decomp['du'], y=df_decomp['share_dir'],
            name='Asa Dir (queda juros)', marker_color=PALETTE['call'],
            hovertemplate='DU: %{x}<br>Asa+: %{y:.1f}%<extra></extra>',
        ))
        fig_stack.add_trace(go.Scatter(
            x=df_decomp['du'], y=df_decomp['jvix'],
            mode='markers+lines', name='JVIX total',
            yaxis='y2',
            line=dict(color='black', width=2),
            marker=dict(size=7),
            hovertemplate='DU: %{x}<br>JVIX: %{y:.2f}%<extra></extra>',
        ))
        fig_stack.update_layout(
            title='Estrutura a Termo — Decomposição ATM / Asa− / Asa+',
            barmode='stack',
            xaxis=dict(title='Dias úteis'),
            yaxis=dict(title='Participação no σ² (%)', ticksuffix='%'),
            yaxis2=dict(title='JVIX (% a.a.)', ticksuffix='%',
                        overlaying='y', side='right', showgrid=False),
            legend=dict(orientation='h', x=0.5, y=-0.15, xanchor='center'),
            template='plotly_white',
            height=450,
        )
        st.plotly_chart(fig_stack, use_container_width=True)


# =============================================================================
# TAB 4 — HISTÓRICO TEMPORAL DO JVIX
# =============================================================================
with tab4:
    st.subheader("Histórico Temporal do JVIX")

    with st.sidebar:
        st.markdown("---")
        st.subheader("Histórico JVIX")
        horizonte_hist = st.slider("Horizonte histórico (DUs)", 5, 126, 21, 1, key="horizonte_hist")

    with st.spinner("Calculando JVIX histórico (pode levar alguns segundos)..."):
        df_hist_raw = load_full_history()
        df_jvix_hist = calcular_jvix_historico(df_hist_raw, target_dias=horizonte_hist)

    if df_jvix_hist.empty:
        st.warning("Não foi possível calcular o histórico do JVIX.")
    else:
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Scatter(
            x=df_jvix_hist['DT'],
            y=df_jvix_hist['JVIX'],
            mode='lines+markers',
            name=f'JVIX {horizonte_hist}DU',
            line=dict(color=PALETTE['call'], width=2),
            marker=dict(size=4),
            hovertemplate='%{x|%d/%m/%Y}<br>JVIX: %{y:.2f}%<extra></extra>',
        ))
        fig_hist.add_trace(go.Scatter(
            x=df_jvix_hist['DT'],
            y=df_jvix_hist['TAXA_DI'],
            mode='lines',
            name='Taxa DI',
            line=dict(color=PALETTE['taxa_di'], width=1.5, dash='dot'),
            hovertemplate='%{x|%d/%m/%Y}<br>Taxa DI: %{y:.3f}%<extra></extra>',
        ))
        fig_hist.update_layout(
            title=f'JVIX {horizonte_hist}DU — Histórico Temporal',
            xaxis_title='Data',
            yaxis_title='% a.a.',
            yaxis=dict(ticksuffix='%'),
            template='plotly_white',
            height=450,
            legend=dict(orientation='h', x=0.5, y=-0.12, xanchor='center'),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # Estatísticas descritivas
        st.markdown("**Estatísticas do período**")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Atual", f"{df_jvix_hist['JVIX'].iloc[-1]:.2f}%")
        c2.metric("Mínimo", f"{df_jvix_hist['JVIX'].min():.2f}%")
        c3.metric("Máximo", f"{df_jvix_hist['JVIX'].max():.2f}%")
        c4.metric("Média", f"{df_jvix_hist['JVIX'].mean():.2f}%")

        st.dataframe(
            df_jvix_hist.assign(DT=df_jvix_hist['DT'].dt.strftime('%d/%m/%Y'))
                        .rename(columns={'DT': 'Data', 'JVIX': 'JVIX (%)', 'TAXA_DI': 'Taxa DI (%)'})
                        .sort_values('Data', ascending=False)
                        .reset_index(drop=True),
            use_container_width=True,
            hide_index=True,
        )
