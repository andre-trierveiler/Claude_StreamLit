import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def black_scholes(S, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0:
        return max(S - K, 0) if tipo == 'C' else max(K - S, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if tipo == 'C':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def black_scholes76(F, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0:
        return max((F - K) if tipo == 'C' else (K - F), 0)
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    df = np.exp(-r * T)
    if tipo == 'C':
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def volatilidade_implicita(S, K, T, r, preco_observado, tipo):
    try:
        f = lambda sigma: black_scholes(S, K, T, r, sigma, tipo) - preco_observado
        return brentq(f, 1e-6, 3.0)
    except (ValueError, RuntimeError):
        return np.nan


def volatilidade_implicita_76(F, K, T, r, preco_observado, tipo, bounds=(1e-6, 20.0)):
    try:
        f = lambda sigma: black_scholes76(F, K, T, r, sigma, tipo) - preco_observado
        return brentq(f, *bounds, xtol=1e-8, maxiter=500)
    except (ValueError, RuntimeError):
        return np.nan


def calcular_d1(F, K, T, r, sigma):
    return (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))


def calcular_d2(F, K, T, r, sigma):
    d1 = calcular_d1(F, K, T, r, sigma)
    return d1 - sigma * np.sqrt(T)


def func_delta(F, K, T, r, sigma, tipo):
    df = np.exp(-r * T)
    if T <= 0 or sigma <= 0:
        if tipo == 'C':
            return 1.0 if F > K else 0.0
        else:
            return -1.0 if F < K else 0.0
    d1 = calcular_d1(F, K, T, r, sigma)
    if tipo == 'C':
        return df * norm.cdf(d1)
    else:
        return -df * norm.cdf(-d1)


def func_gamma(F, K, T, r, sigma, tipo):
    df = np.exp(-r * T)
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = calcular_d1(F, K, T, r, sigma)
    return df * norm.pdf(d1) / (F * sigma * np.sqrt(T))


def func_vega(F, K, T, r, sigma, tipo):
    df = np.exp(-r * T)
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = calcular_d1(F, K, T, r, sigma)
    return df * F * norm.pdf(d1) * np.sqrt(T) / 100


def func_theta(F, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = calcular_d1(F, K, T, r, sigma)
    d2 = calcular_d2(F, K, T, r, sigma)
    df = np.exp(-r * T)
    termo_comum = -df * (F * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    if tipo == 'C':
        return (termo_comum + r * df * (F * norm.cdf(+d1) - K * norm.cdf(+d2))) / 252
    else:
        return (termo_comum + r * df * (-F * norm.cdf(-d1) + K * norm.cdf(-d2))) / 252


def func_rho(F, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = calcular_d1(F, K, T, r, sigma)
    d2 = calcular_d2(F, K, T, r, sigma)
    df = np.exp(-r * T)
    if tipo == 'C':
        return -T * df * (F * norm.cdf(+d1) - K * norm.cdf(+d2)) / 100
    else:
        return -T * df * (-F * norm.cdf(-d1) + K * norm.cdf(-d2)) / 100


def func_vanna(F, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = calcular_d1(F, K, T, r, sigma)
    d2 = calcular_d2(F, K, T, r, sigma)
    return -norm.pdf(d1) * d2 / sigma


def func_volga(F, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = calcular_d1(F, K, T, r, sigma)
    d2 = calcular_d2(F, K, T, r, sigma)
    vega = func_vega(F, K, T, r, sigma, tipo) * 100
    return vega * d1 * d2 / sigma / 100


def func_charm(F, K, T, r, sigma, tipo):
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = calcular_d1(F, K, T, r, sigma)
    d2 = calcular_d2(F, K, T, r, sigma)
    df = np.exp(-r * T)
    termo_comum = df * norm.pdf(d1) * d2 / (2 * T)
    if tipo == 'C':
        return (-r * df * norm.cdf(d1) + termo_comum) / 252
    else:
        return (r * df * norm.cdf(-d1) + termo_comum) / 252
