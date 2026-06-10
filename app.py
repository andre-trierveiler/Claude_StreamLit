import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st


#python -m streamlit run C:\Users\andre\VSCodeProjects\Claude_StreamLit\app.py --server.address localhost --server.port 7895

st.set_page_config(
    page_title="IDI Options Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

from utils.data import load_data

st.title("IDI Options Dashboard")

with st.spinner("Carregando dados e calculando vol implícita e gregas..."):
    df = load_data()

st.session_state["df"] = df

st.success(f"Dados carregados: {len(df):,} opções | {df['DT_VENCIMENTO'].nunique()} vencimentos")

st.dataframe(
    df[["DT_VENCIMENTO", "SG_TIPOOPC", "TIPO", "VL_PRECO_EXERC", "STRIKE_TX",
        "VL_PRECO", "VOL_IMPLICITA", "DELTA", "GAMMA", "VEGA", "THETA"]].head(50),
    use_container_width=True,
)
