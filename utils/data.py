import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import streamlit as st
from utils.pricing import (
    volatilidade_implicita, volatilidade_implicita_76,
    black_scholes76,
    func_delta, func_gamma, func_vega, func_theta,
    func_rho, func_vanna, func_volga, func_charm,
)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_JSON_PATH = os.path.join(_ROOT, 'OPD IDI.json')


def _enriquecer(df: pd.DataFrame) -> pd.DataFrame:
    """Calcula colunas derivadas de vol implícita e gregas em cima de um df bruto."""
    df = df.copy()
    df['DT_VENCIMENTO'] = pd.to_datetime(df['DT_VENCIMENTO'], format='%Y-%m-%d')

    df['MONEYNESS'] = (
        round(
            (df['IDI_SPOT'] * (1 + df['TAXA_DI'] / 100) ** (df['DU'] / 252) / df['VL_PRECO_EXERC'])
            / 0.00005
        ) * 0.00005
    )
    df['MONEYNESS_BPS'] = (df['STRIKE_TX'] - df['TAXA_DI']) * 100
    df['MONEYNESS_MTM'] = (
        round(
            (df['VL_PRECO_EXERC'] / 100 - df['IDI_SPOT'] * (1 + df['TAXA_DI'] / 100) ** (df['DU'] / 252) / 100),
            0,
        ) * 100
    )
    df['MONEYNESS_BPS_ABS'] = round(abs((df['STRIKE_TX'] - df['TAXA_DI'])) * 100, 0)
    df['MONEYNESS_MTM_ABS'] = round(
        abs(df['VL_PRECO_EXERC'] / 100 - df['IDI_SPOT'] * (1 + df['TAXA_DI'] / 100) ** (df['DU'] / 252) / 100),
        0,
    ) * 100

    df['TIPO'] = df['SG_TIPOOPC'].map({'C': 'Call', 'V': 'Put'})
    df['IDI_PROJ_ATM'] = df['IDI_SPOT'] * (1 + df['TAXA_DI'] / 100) ** (df['DU'] / 252)

    df['VOL_IMPLICITA'] = df.apply(
        lambda row: volatilidade_implicita(
            preco_observado=row['VL_PRECO'],
            S=row['IDI_SPOT'],
            K=row['VL_PRECO_EXERC'],
            T=row['DU'] / 252,
            r=np.log(1 + row['TAXA_DI'] / 100),
            tipo=row['SG_TIPOOPC'],
        ),
        axis=1,
    )

    df['VOL_IMPLICITA_76'] = df.apply(
        lambda row: volatilidade_implicita_76(
            preco_observado=row['VL_PRECO'],
            F=row['IDI_SPOT'] * (1 + row['TAXA_DI'] / 100) ** (row['DU'] / 252),
            K=row['VL_PRECO_EXERC'],
            T=row['DU'] / 252,
            r=row['TAXA_DI'] / 100,
            tipo=row['SG_TIPOOPC'],
        ),
        axis=1,
    )

    df['VOL_IMPLICITA_76_linha'] = df.apply(
        lambda row: volatilidade_implicita_76(
            preco_observado=row['VL_PRECO'],
            F=row['IDI_SPOT'] * (1 + row['TAXA_DI'] / 100) ** (row['DU'] / 252),
            K=row['VL_PRECO_EXERC'],
            T=row['DU'] / 252,
            r=np.log(1 + row['TAXA_DI'] / 100),
            tipo=row['SG_TIPOOPC'],
        ),
        axis=1,
    )

    mask = df['VOL_IMPLICITA'].notna()

    for nome, func in [
        ('DELTA', func_delta),
        ('GAMMA', func_gamma),
        ('VEGA', func_vega),
        ('THETA', func_theta),
        ('RHO', func_rho),
        ('VANNA', func_vanna),
        ('VOLGA', func_volga),
        ('CHARM', func_charm),
    ]:
        df.loc[mask, nome] = df[mask].apply(
            lambda row, f=func: f(
                F=row['IDI_SPOT'] * (1 + row['TAXA_DI'] / 100) ** (row['DU'] / 252),
                K=row['VL_PRECO_EXERC'],
                T=row['DU'] / 252,
                r=np.log(1 + row['TAXA_DI'] / 100),
                sigma=row['VOL_IMPLICITA'],
                tipo=row['SG_TIPOOPC'],
            ),
            axis=1,
        )

    df.loc[mask, 'PRECO_TEORICO'] = df[mask].apply(
        lambda row: black_scholes76(
            F=row['IDI_SPOT'] * (1 + row['TAXA_DI'] / 100) ** (row['DU'] / 252),
            K=row['VL_PRECO_EXERC'],
            T=row['DU'] / 252,
            r=np.log(1 + row['TAXA_DI'] / 100),
            sigma=row['VOL_IMPLICITA_76'],
            tipo=row['SG_TIPOOPC'],
        ),
        axis=1,
    )

    df.loc[mask, 'ERRO_PRECO'] = df.loc[mask, 'VL_PRECO'] - df.loc[mask, 'PRECO_TEORICO']
    df['DELTA_INV'] = np.where(df['SG_TIPOOPC'] == 'C', df['DELTA'] - 1, df['DELTA'])
    df['R_CONT'] = np.log(1 + df['TAXA_DI'] / 100)
    df['F'] = df['IDI_SPOT'] * (1 + df['TAXA_DI'] / 100) ** (df['DU'] / 252)
    df['TAXA_DI_R'] = np.exp(-df['R_CONT'] * df['DU'] / 252)
    df['F_LINHA'] = df['IDI_SPOT'] * np.exp(df['R_CONT'] * df['DU'] / 252)
    df['S_LINHA'] = df['F'] * np.exp(-df['R_CONT'] * df['DU'] / 252)

    return df


@st.cache_data
def load_full_history() -> pd.DataFrame:
    """Carrega todo o histórico do JSON sem enriquecer (para cálculos rápidos de prêmio)."""
    df = pd.read_json(_JSON_PATH)
    df['DT'] = pd.to_datetime(df['DT'], format='%Y-%m-%d')
    df['DT_VENCIMENTO'] = pd.to_datetime(df['DT_VENCIMENTO'], format='%Y-%m-%d')
    return df


@st.cache_data
def load_data():
    df_full = pd.read_json(_JSON_PATH)
    ultimo_dia = pd.to_datetime(df_full['DT']).max()
    df = df_full[df_full['DT'] == ultimo_dia].copy().reset_index(drop=True)
    return _enriquecer(df)
