import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from utils.pricing import volatilidade_implicita


# ---------------------------------------------------------------------------
# Função auxiliar extraída de dentro de calcular_jvix para uso compartilhado
# (corrige o bug de jvix_term_structure que chamava variancia_vcto_standalone)
# ---------------------------------------------------------------------------
def _variancia_vcto(df_valido, vcto):
    """
    Calcula a variância modelo-free para um vencimento.
    σ² = (2/T) * Σ [ΔK/K²] * e^(rT) * O(K) - (1/T)[F/K*-1]²

    Retorna (sigma2_ajustado, du, chain_df).
    """
    sub = df_valido[df_valido['DT_VENCIMENTO'] == vcto].copy()

    T  = sub['T'].iloc[0]
    r  = sub['TAXA_DI_dec'].iloc[0]
    F  = sub['F'].iloc[0]
    du = sub['DU'].iloc[0]

    calls = sub[sub['SG_TIPOOPC'] == 'C'].sort_values('VL_PRECO_EXERC')
    puts  = sub[sub['SG_TIPOOPC'] == 'V'].sort_values('VL_PRECO_EXERC')

    K_star_idx = sub['VL_PRECO_EXERC'].sub(F).abs().idxmin()
    K_star     = sub.loc[K_star_idx, 'VL_PRECO_EXERC']

    puts_otm  = puts[puts['VL_PRECO_EXERC']  <= K_star].copy()
    calls_otm = calls[calls['VL_PRECO_EXERC'] >= K_star].copy()

    atm_call = calls[calls['VL_PRECO_EXERC'] == K_star]['VL_PRECO']
    atm_put  = puts[puts['VL_PRECO_EXERC']   == K_star]['VL_PRECO']
    if not atm_call.empty and not atm_put.empty:
        preco_atm = (atm_call.values[0] + atm_put.values[0]) / 2
    elif not atm_call.empty:
        preco_atm = atm_call.values[0]
    else:
        preco_atm = atm_put.values[0]

    chain = pd.concat([
        puts_otm[['VL_PRECO_EXERC', 'VL_PRECO']],
        pd.DataFrame({'VL_PRECO_EXERC': [K_star], 'VL_PRECO': [preco_atm]}),
        calls_otm[['VL_PRECO_EXERC', 'VL_PRECO']],
    ]).drop_duplicates('VL_PRECO_EXERC').sort_values('VL_PRECO_EXERC').reset_index(drop=True)

    K = chain['VL_PRECO_EXERC'].values
    O = chain['VL_PRECO'].values

    if len(K) < 3:
        return np.nan, du, chain

    dK       = np.zeros(len(K))
    dK[0]    = K[1] - K[0]
    dK[-1]   = K[-1] - K[-2]
    dK[1:-1] = (K[2:] - K[:-2]) / 2

    contrib = (dK / K**2) * np.exp(r * T) * O
    chain['dK']      = dK
    chain['contrib'] = (2 / T) * contrib

    sigma2  = (2 / T) * contrib.sum()
    ajuste  = (1 / T) * (F / K_star - 1) ** 2

    return max(sigma2 - ajuste, 0), du, chain


# ---------------------------------------------------------------------------
# preparar_df_valido
# ---------------------------------------------------------------------------
def preparar_df_valido(df):
    df = df.copy()
    df['T']          = df['DU'] / 252
    df['TAXA_DI_dec'] = df['TAXA_DI'] / 100
    df['F']          = df['IDI_SPOT'] * (1 + df['TAXA_DI_dec']) ** df['T']
    df['moneyness']  = (df['VL_PRECO_EXERC'] - df['F']).abs() / df['F']
    return df[
        df['VOL_IMPLICITA'].notna() &
        (df['VOL_IMPLICITA'] > 0) &
        (df['moneyness'] <= 0.5) &
        (df['VL_PRECO'] > 0.001)
    ].copy()


# ---------------------------------------------------------------------------
# calcular_jvix — código intocável (exceto extração de variancia_vcto)
# ---------------------------------------------------------------------------
def calcular_jvix(df_valido, vcto_proximo=None, vcto_seguinte=None, target_dias=30):
    """
    Calcula o JVIX — índice de volatilidade esperada dos juros brasileiros.
    Metodologia CBOE adaptada para opções de IDI.
    Interpolação entre dois vencimentos para fixar o horizonte em target_dias DUs.
    """

    vctos = sorted(df_valido['DT_VENCIMENTO'].unique())
    du_por_vcto = {
        v: int(df_valido[df_valido['DT_VENCIMENTO'] == v]['DU'].iloc[0])
        for v in vctos
    }

    if vcto_proximo is None or vcto_seguinte is None:
        candidatos = sorted([(v, du) for v, du in du_por_vcto.items() if du >= 5],
                            key=lambda x: x[1])
        if len(candidatos) < 2:
            return None

        diffs = [(v, du, abs(du - target_dias)) for v, du in candidatos]
        diffs_sorted = sorted(diffs, key=lambda x: x[2])

        vcto1 = diffs_sorted[0][0]
        du1   = diffs_sorted[0][1]

        vcto2_candidatos = [(v, du) for v, du, _ in diffs_sorted
                            if v != vcto1 and du != du1]
        if not vcto2_candidatos:
            return None
        vcto2 = vcto2_candidatos[0][0]
        du2   = vcto2_candidatos[0][1]

        if du1 > du2:
            vcto1, vcto2 = vcto2, vcto1
            du1, du2     = du2, du1
    else:
        du1   = du_por_vcto[vcto_proximo]
        du2   = du_por_vcto[vcto_seguinte]
        vcto1 = vcto_proximo
        vcto2 = vcto_seguinte

    sigma2_1, _, chain1 = _variancia_vcto(df_valido, vcto1)
    sigma2_2, _, _      = _variancia_vcto(df_valido, vcto2)

    if np.isnan(sigma2_1) or np.isnan(sigma2_2):
        return None

    T1       = du1 / 252
    T2       = du2 / 252
    N_target = target_dias / 252

    w1 = (T2 - N_target) / (T2 - T1)
    w2 = (N_target - T1) / (T2 - T1)

    sigma2_interp = (T1 * sigma2_1 * w1 + T2 * sigma2_2 * w2) / N_target
    jvix = np.sqrt(max(sigma2_interp, 0)) * 100

    # Enriquece chain com taxa do strike para o gráfico da página
    sub1 = df_valido[df_valido['DT_VENCIMENTO'] == vcto1]
    taxa_di1  = sub1['TAXA_DI'].iloc[0]
    idi_spot1 = sub1['IDI_SPOT'].iloc[0]
    chain1 = chain1.copy()
    chain1['taxa_strike'] = ((chain1['VL_PRECO_EXERC'] / idi_spot1) ** (252 / du1) - 1) * 100
    K_star1 = sub1['VL_PRECO_EXERC'].sub(
        sub1['F'].iloc[0]
    ).abs()
    k_star_val = sub1.loc[K_star1.idxmin(), 'VL_PRECO_EXERC']
    chain1['lado'] = np.where(chain1['VL_PRECO_EXERC'] < k_star_val, 'asa_esq',
                     np.where(chain1['VL_PRECO_EXERC'] == k_star_val, 'atm', 'asa_dir'))

    return {
        'jvix':     jvix,
        'sigma2_1': sigma2_1,
        'sigma2_2': sigma2_2,
        'vcto1':    vcto1,
        'vcto2':    vcto2,
        'du1':      du1,
        'du2':      du2,
        'w1':       w1,
        'w2':       w2,
        'taxa_di1': taxa_di1,
        'chain1':   chain1,
    }


# ---------------------------------------------------------------------------
# jvix_term_structure — bug corrigido: usa _variancia_vcto diretamente
# ---------------------------------------------------------------------------
def jvix_term_structure(df_valido):
    """
    Calcula o JVIX para cada vencimento (sem interpolação),
    montando a estrutura a termo da volatilidade esperada.
    """
    vctos = sorted(df_valido['DT_VENCIMENTO'].unique())
    resultados = []

    for vcto in vctos:
        sigma2, du, _ = _variancia_vcto(df_valido, vcto)
        if np.isnan(sigma2):
            continue

        sub      = df_valido[df_valido['DT_VENCIMENTO'] == vcto]
        n_K      = len(sub['VL_PRECO_EXERC'].unique())
        taxa_di  = sub['TAXA_DI'].iloc[0]
        jvix_vcto = np.sqrt(sigma2) * 100

        resultados.append({
            'vcto':      vcto,
            'du':        int(du),
            'TAXA_DI':   taxa_di,
            'jvix':      jvix_vcto,
            'sigma2':    sigma2,
            'n_strikes': n_K,
        })

    return pd.DataFrame(resultados)


# ---------------------------------------------------------------------------
# calcular_jvix_historico — calcula JVIX pontual para cada data do histórico
# ---------------------------------------------------------------------------
def _enriquecer_vol_leve(df_dia: pd.DataFrame) -> pd.DataFrame:
    """Calcula apenas VOL_IMPLICITA para uso no cálculo de JVIX histórico."""
    df = df_dia.copy()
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
    return df


def calcular_jvix_historico(df_hist: pd.DataFrame, target_dias: int = 21) -> pd.DataFrame:
    """
    Recebe o histórico completo (load_full_history) e retorna um DataFrame com
    colunas DT e JVIX calculado para cada data útil.
    """
    resultados = []
    datas = sorted(df_hist['DT'].unique())

    for dt in datas:
        df_dia = df_hist[df_hist['DT'] == dt].copy()
        df_dia = _enriquecer_vol_leve(df_dia)
        df_valido_dia = preparar_df_valido(df_dia)
        if df_valido_dia.empty:
            continue
        res = calcular_jvix(df_valido_dia, target_dias=target_dias)
        if res is None:
            continue
        taxa_di = df_dia['TAXA_DI'].iloc[0]
        resultados.append({'DT': dt, 'JVIX': res['jvix'], 'TAXA_DI': taxa_di})

    return pd.DataFrame(resultados)


# ---------------------------------------------------------------------------
# calcular_jvix_decomposto — código intocável
# ---------------------------------------------------------------------------
def calcular_jvix_decomposto(df_valido, vcto, plot=False):
    """
    Calcula o JVIX e decompõe em componentes ATM, asa esquerda e asa direita.
    """
    sub  = df_valido[df_valido['DT_VENCIMENTO'] == vcto].copy()
    T    = sub['T'].iloc[0]
    r    = sub['TAXA_DI_dec'].iloc[0]
    F    = sub['F'].iloc[0]
    du   = int(sub['DU'].iloc[0])
    taxa = sub['TAXA_DI'].iloc[0]

    calls = sub[sub['SG_TIPOOPC'] == 'C'].sort_values('VL_PRECO_EXERC')
    puts  = sub[sub['SG_TIPOOPC'] == 'V'].sort_values('VL_PRECO_EXERC')

    K_star_idx = sub['VL_PRECO_EXERC'].sub(F).abs().idxmin()
    K_star     = sub.loc[K_star_idx, 'VL_PRECO_EXERC']

    atm_call = calls[calls['VL_PRECO_EXERC'] == K_star]['VL_PRECO']
    atm_put  = puts[puts['VL_PRECO_EXERC']   == K_star]['VL_PRECO']
    if not atm_call.empty and not atm_put.empty:
        preco_atm = (atm_call.values[0] + atm_put.values[0]) / 2
    elif not atm_call.empty:
        preco_atm = atm_call.values[0]
    else:
        preco_atm = atm_put.values[0]

    puts_otm  = puts[puts['VL_PRECO_EXERC']   < K_star].copy()
    calls_otm = calls[calls['VL_PRECO_EXERC'] > K_star].copy()
    atm_row   = pd.DataFrame({'VL_PRECO_EXERC': [K_star], 'VL_PRECO': [preco_atm]})

    chain = pd.concat([
        puts_otm[['VL_PRECO_EXERC', 'VL_PRECO']],
        atm_row,
        calls_otm[['VL_PRECO_EXERC', 'VL_PRECO']],
    ]).drop_duplicates('VL_PRECO_EXERC').sort_values('VL_PRECO_EXERC').reset_index(drop=True)

    K = chain['VL_PRECO_EXERC'].values
    O = chain['VL_PRECO'].values

    dK       = np.zeros(len(K))
    dK[0]    = K[1] - K[0]
    dK[-1]   = K[-1] - K[-2]
    dK[1:-1] = (K[2:] - K[:-2]) / 2

    df_  = np.exp(r * T)
    contrib = (2 / T) * (dK / K**2) * df_ * O

    chain = chain.copy()
    chain['dK']      = dK
    chain['contrib'] = contrib
    chain['lado']    = np.where(chain['VL_PRECO_EXERC'] < K_star,  'asa_esq',
                       np.where(chain['VL_PRECO_EXERC'] == K_star, 'atm', 'asa_dir'))

    ajuste_forward = (1 / T) * (F / K_star - 1) ** 2

    contrib_atm  = chain[chain['lado'] == 'atm']['contrib'].sum()
    contrib_esq  = chain[chain['lado'] == 'asa_esq']['contrib'].sum()
    contrib_dir  = chain[chain['lado'] == 'asa_dir']['contrib'].sum()

    sigma2_atm   = max(contrib_atm - ajuste_forward, 0)
    sigma2_total = max(contrib_esq + contrib_atm + contrib_dir - ajuste_forward, 0)
    contrib_skew = contrib_dir - contrib_esq

    jvix_total = np.sqrt(sigma2_total) * 100
    vol_atm    = np.sqrt(sigma2_atm)   * 100 if sigma2_atm  > 0 else 0.0
    vol_esq    = np.sqrt(contrib_esq)  * 100
    vol_dir    = np.sqrt(contrib_dir)  * 100

    share_atm = contrib_atm / sigma2_total * 100 if sigma2_total > 0 else 0.0
    share_esq = contrib_esq / sigma2_total * 100 if sigma2_total > 0 else 0.0
    share_dir = contrib_dir / sigma2_total * 100 if sigma2_total > 0 else 0.0

    idi_spot = sub['IDI_SPOT'].iloc[0]
    chain['taxa_strike'] = ((chain['VL_PRECO_EXERC'] / idi_spot) ** (252 / du) - 1) * 100

    return dict(
        jvix=jvix_total, vol_atm=vol_atm,
        vol_esq=vol_esq, vol_dir=vol_dir,
        share_atm=share_atm, share_esq=share_esq, share_dir=share_dir,
        contrib_skew=contrib_skew, sigma2_total=sigma2_total,
        taxa_di=taxa, du=du,
        chain=chain,
    )


# ---------------------------------------------------------------------------
# jvix_decomposicao_termo — bug corrigido: chama calcular_jvix_decomposto
# ---------------------------------------------------------------------------
def jvix_decomposicao_termo(df_valido):
    """
    Estrutura a termo da decomposição do JVIX.
    """
    vctos = sorted(df_valido['DT_VENCIMENTO'].unique())
    resultados = []

    for vcto in vctos:
        try:
            m = calcular_jvix_decomposto(df_valido, vcto, plot=False)
            m['vcto'] = vcto
            m['du']   = int(df_valido[df_valido['DT_VENCIMENTO'] == vcto]['DU'].iloc[0])
            resultados.append(m)
        except Exception:
            continue

    return pd.DataFrame(resultados)
