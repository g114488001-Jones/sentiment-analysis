"""PQR sentiment analysis refactored from the source notebook.

Place QIUmodule1.py next to this script or on PYTHONPATH. Provide the
following Excel workbooks in the data directory:
    Ydatastream_20251107.xlsx
    SENTIMENT.xlsx
    pls_sentiment_indices_2023_ (1).xlsx

The default analysis covers July 1965 through December 2023.
"""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from numpy.linalg import lstsq
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler

from QIUmodule1 import pls2step, R2oostest, orthogonal
import scipy.stats as stats



def build_pqr_sentiment_aligned(X, y, tau=0.1):
    """
    建構 PQR 情緒因子 (內建 t 與 t+1 對齊機制)
    X: numpy.ndarray, 全樣本情緒代理變數矩陣 (長度為 T)
    y: numpy.ndarray, 全樣本目標變數 (長度為 T)
    tau: 欲對齊的分位數
    """
    # ==========================================
    # 步驟 0：標準化 X 
    # ==========================================
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    
    # ==========================================
    # 核心修正：處理時間差一期 (X_t vs Y_{t+1})
    # ==========================================
    # X_t 取第 0 期到第 T-2 期 (捨棄最後一筆)
    X_t = X_scaled[:-1, :]
    
    # y_t1 取第 1 期到第 T-1 期 (捨棄第一筆)
    y_t1 = y[1:]
    
    K = X_scaled.shape[1]
    phi_vector = np.zeros(K)
    
    # ==========================================
    # 第一階段：因子負載估計 (Factor Loading Estimation)
    # 使用 X_t 來預測未來的 y_t1
    # ==========================================
    for i in range(K):
        x_col = X_t[:, i]
        
        # 加入截距項
        x_i = sm.add_constant(x_col)
        
        # 配適分量迴歸
        model = sm.QuantReg(y_t1, x_i)
        res = model.fit(q=tau, max_iter=10000, p_tol=1e-6)
        
        # 取得斜率參數
        phi_vector[i] = res.params[1]
        
    # ==========================================
    # 第二階段：橫斷面降維 (Factor Extraction)
    # 這裡必須使用「完整的 X_scaled」(長度為 T)
    # 因為我們要在每個時間點 t，將當期的 X_t 投影到 phi 上產生 S_t
    # ==========================================
    pqr_factor = X_scaled.dot(phi_vector) / np.dot(phi_vector, phi_vector)
    
    # # 需要加截距項(following Giglio's matlab code) -> 最後驗證過的結果是不用加
    # phi_centered = phi_vector - phi_vector.mean()

    # pqr_factor = (
    #     X_scaled @ phi_centered
    #     / np.dot(phi_centered, phi_centered)
    # )

    # 標準化最終合成的因子
    scaler_factor = StandardScaler()
    pqr_factor_scaled = scaler_factor.fit_transform(pqr_factor.reshape(-1, 1)).flatten()
    
    return pqr_factor_scaled, phi_vector

# ==========================================
# 實作調用 (你現在可以直接丟入等長的陣列，不用自己先切片了！)：
# PQR_factor, loadings = build_pqr_sentiment_aligned(BWvar_o, target_R, tau=0.1)
# ==========================================b


def quantile_loss(u, tau):
    """
    Quantile check loss / pinball loss:
        rho_tau(u) = u * (tau - I(u < 0))
    """
    u = np.asarray(u, dtype=float)

    return u * (
        tau - (u < 0).astype(float)
    )




def dm_west_quantile_test(
    loss_model,
    loss_benchmark,
    max_lag=0
):
    """
    Diebold-Mariano / West-style predictive accuracy test
    based on quantile-loss differentials.

    Loss differential:
        d_t = loss_benchmark_t - loss_model_t

    Therefore:
        d_t > 0  => model performs better
        d_t < 0  => benchmark performs better

    Hypotheses, one-sided:
        H0: E[d_t] <= 0
        H1: E[d_t] > 0

    Parameters
    ----------
    loss_model : array-like
        OOS quantile-loss series from the forecasting model.

    loss_benchmark : array-like
        OOS quantile-loss series from the historical
        unconditional quantile benchmark.

    max_lag : int
        Number of lags used in the Newey-West HAC estimator.
        For a non-overlapping one-step-ahead forecast,
        max_lag=0 is the standard baseline.

    Returns
    -------
    dict
        Test results.
    """

    loss_model = np.asarray(
        loss_model,
        dtype=float
    ).reshape(-1)

    loss_benchmark = np.asarray(
        loss_benchmark,
        dtype=float
    ).reshape(-1)

    if loss_model.shape != loss_benchmark.shape:
        raise ValueError(
            "loss_model and loss_benchmark "
            "must have the same shape."
        )

    valid = (
        np.isfinite(loss_model)
        & np.isfinite(loss_benchmark)
    )

    model = loss_model[valid]
    benchmark = loss_benchmark[valid]

    # d_t > 0 means model beats benchmark
    d = benchmark - model

    n = len(d)

    if n < 2:
        raise ValueError(
            "Not enough valid OOS observations."
        )

    if max_lag < 0:
        raise ValueError(
            "max_lag must be non-negative."
        )

    if max_lag >= n:
        raise ValueError(
            "max_lag must be smaller than "
            "the number of OOS observations."
        )

    mean_d = np.mean(d)
    d_centered = d - mean_d

    # -----------------------------------------------------
    # Newey-West HAC long-run variance
    # -----------------------------------------------------

    # Lag-0 autocovariance
    gamma_0 = (
        d_centered @ d_centered
    ) / n

    long_run_variance = gamma_0

    for lag in range(1, max_lag + 1):

        gamma_lag = (
            d_centered[lag:]
            @ d_centered[:-lag]
        ) / n

        # Bartlett kernel weight
        weight = 1.0 - lag / (max_lag + 1)

        long_run_variance += (
            2.0 * weight * gamma_lag
        )

    if long_run_variance <= 0:
        raise ValueError(
            "Estimated long-run variance is non-positive. "
            "Check the loss series or HAC lag choice."
        )

    se_mean = np.sqrt(
        long_run_variance / n
    )

    test_stat = mean_d / se_mean

    # One-sided:
    # H1: model has lower expected loss
    p_value_one_sided = norm.sf(test_stat)

    # Also retain conventional two-sided p-value
    p_value_two_sided = (
        2.0 * norm.sf(abs(test_stat))
    )

    return {
        "n_oos": n,
        "mean_loss_differential": mean_d,
        "hac_lag": max_lag,
        "long_run_variance": long_run_variance,
        "standard_error": se_mean,
        "test_statistic": test_stat,
        "p_value_one_sided": p_value_one_sided,
        "p_value_two_sided": p_value_two_sided
    }


def significance_stars(p_value):

    if p_value < 0.01:
        return "***"
    elif p_value < 0.05:
        return "**"
    elif p_value < 0.10:
        return "*"
    else:
        return ""


def load_market_data(data_dir, et_date, st_date):
    """Load market data."""
    # st_dateyf = '1965-07-01'
    # et_dateyf = '2023-12-01'

    ydstr =  pd.read_excel(data_dir / "Ydatastream_20251107.xlsx", header=None, skiprows=1)
    ttyf = (ydstr.iloc[:, 0] >= st_date) & (ydstr.iloc[:, 0] <= et_date)
    ydstr = ydstr.loc[ttyf].copy()

    Rf = ydstr.iloc[:, 1].to_numpy()
    SPvw =ydstr.iloc[:, 2].to_numpy()
    logrv = ydstr.iloc[:, 3].to_numpy()
    logvol = ydstr.iloc[:, 4].to_numpy()
    logilliq = ydstr.iloc[:, 5].to_numpy()

    tdate = ydstr.iloc[:, 0].to_numpy()

    # Excess returns
    logRx = np.log1p(SPvw) - np.log1p(Rf)   # log(1+SPvw) - log(1+Rf) -> for in- & oos-forecasting

    return logRx, logilliq, logrv, logvol, tdate


def load_sentiment_proxies(data_dir, et_date):
    """Load sentiment proxies."""
    file_path = data_dir / "SENTIMENT.xlsx"
    BW = pd.read_excel(file_path, sheet_name="DATA", header=None, skiprows=2)

    # 日期欄（YYYYMM）轉數值並篩選 196307 ~ et_date
    tt = (BW.iloc[:, 0] >= 196307) & (BW.iloc[:, 0] <= et_date)
    BW = BW.loc[tt].copy()


    # 會用到的欄位先轉成數值
    for c in [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]:
        BW[c] = pd.to_numeric(BW[c], errors="coerce")

    T = len(BW)

    # === year-to-year macro成長 (12期 YoY) ===
    gIndpro = np.full(T, np.nan)
    gIndpro[12:] = BW.iloc[12:, 8].to_numpy() / BW.iloc[:-12, 8].to_numpy() - 1

    gEmploy = np.full(T, np.nan)
    gEmploy[12:] = BW.iloc[12:, 13].to_numpy() / BW.iloc[:-12, 13].to_numpy() - 1

    gConsdur = np.full(T, np.nan)
    gConsdur[12:] = (BW.iloc[12:, 9].to_numpy() / BW.iloc[:-12, 9].to_numpy()) / \
                    (BW.iloc[12:, 14].to_numpy() / BW.iloc[:-12, 14].to_numpy()) - 1

    gConsnon = np.full(T, np.nan)
    gConsnon[12:] = (BW.iloc[12:, 10].to_numpy() / BW.iloc[:-12, 10].to_numpy()) / \
                    (BW.iloc[12:, 14].to_numpy() / BW.iloc[:-12, 14].to_numpy()) - 1

    gConsserv = np.full(T, np.nan)
    gConsserv[12:] = (BW.iloc[12:, 11].to_numpy() / BW.iloc[:-12, 11].to_numpy()) / \
                     (BW.iloc[12:, 14].to_numpy() / BW.iloc[:-12, 14].to_numpy()) - 1

    Macro = np.column_stack([gIndpro, gEmploy, gConsdur, gConsnon, gConsserv, BW.iloc[:, 12].to_numpy()])

    # === sentiment proxies ===
    pdnd = -BW.iloc[:, 3]
    cefd = -BW.iloc[:, 6]
    pdnd = pdnd.rolling(12, min_periods=1).mean().to_numpy()
    cefd = cefd.rolling(12, min_periods=1).mean().to_numpy()
    # cefdBW = cefdBW.rolling(12, min_periods=1).mean().to_numpy()


    s = BW.iloc[:, 7].to_numpy()

    # nipo 與 ripo（12M MA 後再取比）
    nipo = BW.iloc[:, 5].rolling(12, min_periods=1).mean().to_numpy()
    ma_num = (BW.iloc[:, 4] * BW.iloc[:, 5]).rolling(12, min_periods=1).mean().to_numpy()
    ma_den = BW.iloc[:, 5].rolling(12, min_periods=1).mean().to_numpy()
    ripo = ma_num / ma_den

    # === restrict to 196507--202012 ===
    cefd   = cefd[24:]          # 25:end
    s      = s[24:]             # 25:end
    nipo   = nipo[24:]          # 25:end
    Macro1 = Macro[24:, :]      # 25:end, :

    # === t-12 的使用（對齊到 13:end-12）===
    pdnd   = pdnd[12:-12]       # 13:end-12
    ripo   = ripo[12:-12]       # 13:end-12
    Macro2 = Macro[12:-12, :]   # 13:end-12, :

    return Macro1, Macro2, cefd, nipo, pdnd, ripo, s


def load_huang_reference(data_dir, et_date, st_date):
    """Load the Huang index and build the monthly date index."""
    senti_H = pd.read_excel(data_dir / "pls_sentiment_indices_2023_ (1).xlsx", index_col=0).dropna()

    col = 'PLS_SENT othogonalized (to macro econ vars)'
    senti_H.index = pd.to_datetime(senti_H.index.astype(str), format="%Y%m")

    st = pd.to_datetime(str(st_date), format="%Y%m")
    et = pd.to_datetime(str(et_date), format="%Y%m")
    date_index = pd.date_range(start=st, end=et, freq='MS')

    return col, date_index, senti_H


def fit_reference_pls(
    Macro1, Macro2, cefd, date_index, logRx, logilliq, logrv, logvol, nipo, orthogonalize, pdnd, ripo, s,
):
    """Fit reference pls."""
    if orthogonalize == 0:
        print('The results are based on PLS that is not orthogonalized by macro variables')
    else:
        print('The results are based on PLS that is orthogonalized by macro variables')

    target_R = np.asarray(logRx).reshape(-1)
    T = target_R.shape[0]

    BWvar1 = np.column_stack([cefd, s, nipo])
    BWvar1_o = orthogonal(BWvar1, Macro1, T)

    BWvar2 = np.column_stack([pdnd, ripo])
    BWvar2_o = orthogonal(BWvar2, Macro2, T)

    BWvar_o = np.column_stack([BWvar1_o, BWvar2_o])
    BWvar = np.column_stack([BWvar1, BWvar2])

    # target_R = np.asarray(logRx).reshape(-1)

    if orthogonalize == 1:
        PLSbased = pls2step(target_R,BWvar_o)
    else :
        PLSbased = pls2step(target_R,BWvar)


    PLSbased = -PLSbased
    PLS_logrx_df = pd.DataFrame(PLSbased, index=date_index, columns=['PLS_LogRx'])

    based = np.asarray(logrv).reshape(-1)

    if orthogonalize == 1:
        PLSbased = pls2step(based,BWvar_o)
    else :
        PLSbased = pls2step(based,BWvar)

    # PLSbased = -PLSbased
    PLS_logrv_df = pd.DataFrame(PLSbased, index=date_index, columns=['PLS_LogRV'])

    based = np.asarray(logvol).reshape(-1)

    if orthogonalize == 1:
        PLSbased = pls2step(based,BWvar_o)
    else :
        PLSbased = pls2step(based,BWvar)

    # PLSbased = -PLSbased
    PLS_logvol_df = pd.DataFrame(PLSbased, index=date_index, columns=['PLS_LogVol'])

    based = np.asarray(logilliq).reshape(-1)

    if orthogonalize == 1:
        PLSbased = pls2step(based,BWvar_o)
    else :
        PLSbased = pls2step(based,BWvar)

    PLSbased = -PLSbased
    PLS_logilliq_df = pd.DataFrame(PLSbased, index=date_index, columns=['PLS_Logilliq'])

    # 1. 合併四個 DataFrame

    PLS_all_df = pd.concat(
        [
            PLS_logrx_df,
            PLS_logrv_df,
            PLS_logvol_df,
            PLS_logilliq_df
        ],
        axis=1,
        join="outer"       # 保留四組資料的所有日期
    ).sort_index()

    # 設定日期欄位名稱
    PLS_all_df.index.name = "Date"

    # print(PLS_all_df)

    # =========================================================
    # 2. 匯出 Excel
    # =========================================================
    # output_path = "PLS_sentiment_indices.xlsx"

    # PLS_all_df.to_excel(
    #     output_path,
    #     sheet_name="PLS Sentiment",
    #     index=True
    # )

    # print(f"Excel 已匯出：{output_path}")

    return BWvar, BWvar1, BWvar2, BWvar_o, PLS_all_df, PLS_logilliq_df, PLS_logrv_df, PLS_logrx_df, PLS_logvol_df, target_R


def analyze_return_quantiles(
    BWvar, BWvar_o, PLS_logrx_df, col, date_index, orthogonalize, senti_H, target_R,
):
    """Analyze return quantiles."""
    target = target_R
    tau_target = 0.1

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    # 要方向校正
    pqr = -PQR_result[0]
    loadings_rx01 = -PQR_result[1]
    PQR_rx01 = pqr.copy()
    PQR_rx01_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_rx01'])
    # loadings_rx01

    # PQR_rx01_df

    # 假設你之前已經跑出 PQR_factor 與 target_R (兩者長度皆為 T)
    # 例如: PQR_factor, loadings = build_pqr_sentiment_aligned(BWvar_o, target_R, tau=0.1)

    pqr = PQR_rx01
    target = target_R
    tau_target = 0.1

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    # 為了跟你的舊 code 一致，將報酬率乘上 100 轉為百分比
    y_lead = target[1:] * 100
    # 取因子 t=0 到 T-2 期
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    X_reg = sm.add_constant(X_lag, has_constant="add")

    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    # 執行配適 (Statsmodels QuantReg 預設會使用強健的標準誤算法來處理異質變異)
    res_is = model_is.fit(q=tau_target)

    # ==========================================
    # 3. 提取結果與 Pseudo R-squared
    # ==========================================
    # 分量迴歸沒有傳統 OLS 的 R-squared，而是使用 Pseudo R-squared (Koenker & Machado, 1999)
    # pseudo_r2 = res_is.prsquared


    print("\n=== Model Summary ===")
    print(res_is.summary())

    # 假設你之前已經跑出 PQR_factor 與 target_R (兩者長度皆為 T)
    # 例如: PQR_factor, loadings = build_pqr_sentiment_aligned(BWvar_o, target_R, tau=0.1)

    pqr = PQR_rx01
    target = target_R
    tau_target = 0.1

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    # 為了跟你的舊 code 一致，將報酬率乘上 100 轉為百分比
    y_lead = target[1:] * 100
    # 取因子 t=0 到 T-2 期
    y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")

    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    # 執行配適 (Statsmodels QuantReg 預設會使用強健的標準誤算法來處理異質變異)
    res_is = model_is.fit(q=tau_target)

    # ==========================================
    # 3. 提取結果與 Pseudo R-squared
    # ==========================================
    # 分量迴歸沒有傳統 OLS 的 R-squared，而是使用 Pseudo R-squared (Koenker & Machado, 1999)
    # pseudo_r2 = res_is.prsquared


    print("\n=== Model Summary ===")
    print(res_is.summary())

    target = target_R
    tau_target = 0.5

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)

    # 要方向校正
    pqr = -PQR_result[0]
    loadings_rx05 = -PQR_result[1]
    PQR_rx05 = pqr.copy()
    PQR_rx05_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_rx05'])

    # PQR[0]

    pqr = PQR_rx05
    target = target_R
    tau_target = 0.5

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100
    X_lag = pqr[:-1]

    X_reg = sm.add_constant(X_lag, has_constant="add")

    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    pqr = PQR_rx05
    target = target_R
    tau_target = 0.5

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    target = target_R
    tau_target = 0.9

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    pqr = -PQR_result[0]
    # 要方向校正 -> 一樣加負號保持consistency
    loadings_rx09 = -PQR_result[1]
    PQR_rx09 = pqr.copy()
    PQR_rx09_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_rx09'])

    # PQR[0]

    pqr = PQR_rx09
    target = target_R
    tau_target = 0.9

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100
    X_lag = pqr[:-1]

    X_reg = sm.add_constant(X_lag, has_constant="add")

    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    pqr = PQR_rx09
    target = target_R
    tau_target = 0.9

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    pqr01 = PQR_rx01
    pqr05 = PQR_rx05
    pqr09 = PQR_rx09
    target = target_R
    tau_target = 0.1

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    X_lag = np.column_stack([pqr01[:-1], pqr05[:-1], pqr09[:-1]])
    # X_lag = np.column_stack([pqr01[:-1], pqr09[:-1]])

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    plt.figure(figsize=(14, 6))
    plt.plot(PQR_rx01_df, label = "PQR_rx01",  linewidth=2)
    plt.plot(PQR_rx05_df, label = "PQR_rx05",  linewidth=2)
    plt.plot(PQR_rx09_df, label = "PQR_rx09",  linewidth=2)
    plt.plot(senti_H[col], label = "Huang", linestyle='--')
    plt.title('PQR Rx Time Series')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    # print(f'Correlation between Huang and our result: {PQR_rx01_df['PQR_rx01'].corr(senti_H[col])}')




    # 定義重大歷史事件的時間點與英文名稱 (避免 matplotlib 顯示亂碼)
    events = {
        '1971-08-15': 'Nixon Shock',
        '1973-10-15': 'First Oil Crisis',
        '1987-10-19': 'Black Monday',
        '1997-07-02': 'Asian Financial Crisis',
        '2000-03-10': 'Dot-com Bubble',
        '2008-09-15': 'Lehman Brothers Collapse',
        '2020-03-11': 'COVID-19 Crash',
        '2022-03-16': 'Fed Aggressive Rate Hikes'
    }

    # 稍微加寬圖表尺寸，讓標籤有更多空間顯示
    plt.figure(figsize=(16, 7))

    # 原始的折線圖
    plt.plot(PQR_rx01_df, label="PQR_rx01", linewidth=2)
    plt.plot(PQR_rx05_df, label="PQR_rx05", linewidth=2)
    plt.plot(PQR_rx09_df, label="PQR_rx09", linewidth=2)
    # plt.plot(senti_H[col], label="Huang", linestyle='--')

    # 迴圈畫出垂直線與加上文字標註
    # 設定 y 軸文字起始位置，請根據你實際資料的 Y 軸最高點 (約 4.0 左右) 微調
    y_pos = 3.8

    for date_str, event_name in events.items():
        # 將字串轉換為 datetime 物件，以對齊 X 軸的時間序列
        dt = pd.to_datetime(date_str)

        # 畫垂直線 (灰色、虛線、半透明)
        plt.axvline(x=dt, color='gray', linestyle=':', alpha=0.8, linewidth=1.5)

        # 標註英文文字 (旋轉 90 度避免擠在一起)
        plt.text(dt, y_pos, f' {event_name}', rotation=90, verticalalignment='top',
                 fontsize=11, color='black', alpha=0.9,
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))

    plt.title('PQR Rx Time Series with Major Financial Events')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # print(f"Correlation between Huang and our result: {PQR_rx01_df['PQR_rx01'].corr(senti_H[col])}")

    sentiment = pd.DataFrame(index = PLS_logrx_df.index)
    sentiment = pd.concat([PLS_logrx_df, PQR_rx01_df, PQR_rx05_df, PQR_rx09_df], axis = 1)

    # 計算相關係數矩陣
    corr_matrix = sentiment.corr()

    print(loadings_rx01, loadings_rx05, loadings_rx09)

    # =========================
    # 1. 建立 PQR coefficient table
    # =========================

    proxies = ["CEFD", "S", "NIPO", "RIPO", "PDND"]

    def flatten_loading(x):
        return np.asarray(x).reshape(-1)

    coef_table = pd.DataFrame(
        {
            "PQR_Rx_0.1": flatten_loading(loadings_rx01),
            "PQR_Rx_0.5": flatten_loading(loadings_rx05),
            "PQR_Rx_0.9": flatten_loading(loadings_rx09),
        },
        index=proxies
    )

    # transpose：讓 proxy 放橫的
    coef_table_T = coef_table.T

    return PQR_rx01, PQR_rx01_df, PQR_rx05, PQR_rx05_df, PQR_rx09, PQR_rx09_df, coef_table_T, corr_matrix, sentiment


def analyze_rv_quantiles(BWvar, BWvar_o, PLS_logrv_df, date_index, logrv, orthogonalize):
    """Analyze rv quantiles."""
    target = logrv
    tau_target = 0.1

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    pqr = PQR_result[0]
    # 不用方向校正
    loadings_rv01 = PQR_result[1]
    PQR_rv01 = pqr.copy()
    PQR_rv01_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_rv01'])

    # PQR[0]

    pqr = PQR_rv01
    target = logrv
    tau_target = 0.1

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    # y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    # X_reg = np.column_stack([y_lag, X_lag])
    # X_reg = sm.add_constant(X_reg, has_constant="add")
    X_reg = sm.add_constant(X_lag, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    target = logrv
    tau_target = 0.5

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    pqr = PQR_result[0]
    # 不用方向校正
    loadings_rv05 = PQR_result[1]
    PQR_rv05 = pqr.copy()
    PQR_rv05_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_rv05'])

    # PQR[0]

    pqr = PQR_rv05
    target = logrv
    tau_target = 0.5

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    #-------------只有單一期時-----------------
    # X_reg = sm.add_constant(X_lag, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    # res_is = model_is.fit(q=tau_target)
    res_is = model_is.fit(q=tau_target, max_iter=5000, p_tol=1e-6)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    target = logrv
    tau_target = 0.9

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    pqr = PQR_result[0]
    # 不用方向校正
    loadings_rv09 = PQR_result[1]
    PQR_rv09 = pqr.copy()
    PQR_rv09_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_rv09'])

    # PQR[0]

    pqr = PQR_rv09
    target = logrv
    tau_target = 0.9

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    # y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    # X_reg = np.column_stack([y_lag, X_lag])
    # X_reg = sm.add_constant(X_reg, has_constant="add")
    X_reg = sm.add_constant(X_lag, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    pqr01 = PQR_rv01
    pqr05 = PQR_rv05
    pqr09 = PQR_rv09
    target = logrv
    tau_target = 0.9

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    X_lag = np.column_stack([pqr01[:-1], pqr05[:-1], pqr09[:-1]])

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    plt.figure(figsize=(14, 6))
    plt.plot(PLS_logrv_df, label = "PLS_logrv")
    plt.plot(PQR_rv01_df, label = "PQR_rv01")
    plt.plot(PQR_rv05_df, label = "PQR_rv05")
    plt.plot(PQR_rv09_df, label = "PQR_rv09")

    # plt.plot(senti_H[col], label = "Huang", linestyle='--')
    plt.title('PLS PQR RV Time Series')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()


    # 定義重大歷史事件的時間點與英文名稱 (避免 matplotlib 顯示亂碼)
    events = {
        '1971-08-15': 'Nixon Shock',
        '1973-10-15': 'First Oil Crisis',
        '1987-10-19': 'Black Monday',
        '1997-07-02': 'Asian Financial Crisis',
        '2000-03-10': 'Dot-com Bubble',
        '2008-09-15': 'Lehman Brothers Collapse',
        '2020-03-11': 'COVID-19 Crash',
        '2022-03-16': 'Fed Aggressive Rate Hikes'
    }

    # 稍微加寬圖表尺寸，讓標籤有更多空間顯示
    plt.figure(figsize=(16, 7))

    # 原始的折線圖
    plt.plot(PQR_rv01_df, label="PQR_rv01", linewidth=2)
    plt.plot(PQR_rv05_df, label="PQR_rv05", linewidth=2)
    plt.plot(PQR_rv09_df, label="PQR_rv09", linewidth=2)
    plt.plot(PLS_logrv_df, label="PLS_logRV", linestyle='--')

    # 迴圈畫出垂直線與加上文字標註
    # 設定 y 軸文字起始位置，請根據你實際資料的 Y 軸最高點 (約 4.0 左右) 微調
    y_pos = 3.8

    for date_str, event_name in events.items():
        # 將字串轉換為 datetime 物件，以對齊 X 軸的時間序列
        dt = pd.to_datetime(date_str)

        # 畫垂直線 (灰色、虛線、半透明)
        plt.axvline(x=dt, color='gray', linestyle=':', alpha=0.8, linewidth=1.5)

        # 標註英文文字 (旋轉 90 度避免擠在一起)
        plt.text(dt, y_pos, f' {event_name}', rotation=90, verticalalignment='top',
                 fontsize=11, color='black', alpha=0.9,
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))

    plt.title('PQR RV Time Series with Major Financial Events')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # print(f"Correlation between Huang and our result: {PQR_rx01_df['PQR_rx01'].corr(senti_H[col])}")

    sentiment = pd.DataFrame(index = PLS_logrv_df.index)
    sentiment = pd.concat([PLS_logrv_df, PQR_rv01_df, PQR_rv05_df, PQR_rv09_df], axis = 1)

    # 計算相關係數矩陣
    corr_matrix = sentiment.corr()

    skewness = stats.skew(logrv)
    kurt = stats.kurtosis(logrv, fisher=False)


    print("=== logrv分配統計檢定 ===")
    print(f"偏態 (Skewness): {skewness:.4f}  (<0 代表左偏)")
    # print(f"超額峰度 (Excess Kurtosis): {excess_kurtosis:.4f}  (>0 代表具有厚尾特徵)")
    print(f"峰度 (Kurtosis): {kurt:.4f}  (>3 代表具有厚尾特徵)")

    # =========================
    # 1. 建立 PQR coefficient table
    # =========================

    proxies = ["CEFD", "S", "NIPO", "RIPO", "PDND"]

    def flatten_loading(x):
        return np.asarray(x).reshape(-1)

    coef_table = pd.DataFrame(
        {
            "PQR_RV_0.1": flatten_loading(loadings_rv01),
            "PQR_RV_0.5": flatten_loading(loadings_rv05),
            "PQR_RV_0.9": flatten_loading(loadings_rv09),
        },
        index=proxies
    )

    # transpose：讓 proxy 放橫的
    coef_table_T = coef_table.T

    return PQR_rv01, PQR_rv01_df, PQR_rv05_df, PQR_rv09, PQR_rv09_df, coef_table_T, corr_matrix, sentiment


def analyze_volume_quantiles(BWvar, BWvar_o, PLS_logvol_df, date_index, logvol, orthogonalize):
    """Analyze volume quantiles."""
    target = logvol
    tau_target = 0.1

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    pqr = PQR_result[0]
    # 不用方向校正
    loadings_vol01 = PQR_result[1]
    PQR_vol01 = pqr.copy()
    PQR_vol01_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_vol01'])

    # PQR[0]

    pqr = PQR_vol01
    target = logvol
    tau_target = 0.1

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    # y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    # X_reg = np.column_stack([y_lag, X_lag])
    # X_reg = sm.add_constant(X_reg, has_constant="add")
    X_reg = sm.add_constant(X_lag, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    target = logvol
    tau_target = 0.5

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    pqr = PQR_result[0]
    # 不用方向校正
    loadings_vol05 = PQR_result[1]
    PQR_vol05 = pqr.copy()
    PQR_vol05_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_vol05'])

    # PQR[0]

    pqr = PQR_vol05
    target = logvol
    tau_target = 0.5

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    # X_reg = np.column_stack([y_lag, X_lag])
    # X_reg = sm.add_constant(X_reg, has_constant="add")
    #-------------只有單一期時-----------------
    X_reg = sm.add_constant(X_lag, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    # res_is = model_is.fit(q=tau_target)
    res_is = model_is.fit(q=tau_target, max_iter=5000, p_tol=1e-6)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    target = logvol
    tau_target = 0.9

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    pqr = PQR_result[0]
    # 不用方向校正
    loadings_vol09 = PQR_result[1]
    PQR_vol09 = pqr.copy()
    PQR_vol09_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_vol09'])

    # PQR[0]

    pqr = PQR_vol09
    target = logvol
    tau_target = 0.9

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    # y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    # X_reg = sm.add_constant(X_lag, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    pqr01 = PQR_vol01
    pqr05 = PQR_vol05
    pqr09 = PQR_vol09
    target = logvol
    tau_target = 0.9

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    X_lag = np.column_stack([pqr01[:-1], pqr05[:-1], pqr09[:-1]])

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())


    # 定義重大歷史事件的時間點與英文名稱 (避免 matplotlib 顯示亂碼)
    events = {
        '1971-08-15': 'Nixon Shock',
        '1973-10-15': 'First Oil Crisis',
        '1987-10-19': 'Black Monday',
        '1997-07-02': 'Asian Financial Crisis',
        '2000-03-10': 'Dot-com Bubble',
        '2008-09-15': 'Lehman Brothers Collapse',
        '2020-03-11': 'COVID-19 Crash',
        '2022-03-16': 'Fed Aggressive Rate Hikes'
    }

    # 稍微加寬圖表尺寸，讓標籤有更多空間顯示
    plt.figure(figsize=(16, 7))

    # 原始的折線圖
    plt.plot(PQR_vol01_df, label="PQR_vol01", linewidth=2)
    plt.plot(PQR_vol05_df, label="PQR_vol05", linewidth=2)
    plt.plot(PQR_vol09_df, label="PQR_vol09", linewidth=2)
    plt.plot(PLS_logvol_df, label="PLS_logVol", linestyle='--')

    # 迴圈畫出垂直線與加上文字標註
    # 設定 y 軸文字起始位置，請根據你實際資料的 Y 軸最高點 (約 4.0 左右) 微調
    y_pos = 3.8

    for date_str, event_name in events.items():
        # 將字串轉換為 datetime 物件，以對齊 X 軸的時間序列
        dt = pd.to_datetime(date_str)

        # 畫垂直線 (灰色、虛線、半透明)
        plt.axvline(x=dt, color='gray', linestyle=':', alpha=0.8, linewidth=1.5)

        # 標註英文文字 (旋轉 90 度避免擠在一起)
        plt.text(dt, y_pos, f' {event_name}', rotation=90, verticalalignment='top',
                 fontsize=11, color='black', alpha=0.9,
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))

    plt.title('PQR Vol Time Series with Major Financial Events')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # print(f"Correlation between Huang and our result: {PQR_rx01_df['PQR_rx01'].corr(senti_H[col])}")

    sentiment = pd.DataFrame(index = PLS_logvol_df.index)
    sentiment = pd.concat([PLS_logvol_df, PQR_vol01_df, PQR_vol05_df, PQR_vol09_df], axis = 1)

    # 計算相關係數矩陣
    corr_matrix = sentiment.corr()

    skewness = stats.skew(logvol)
    kurt = stats.kurtosis(logvol, fisher=False)


    print("=== logvol分配統計檢定 ===")
    print(f"偏態 (Skewness): {skewness:.4f}  (<0 代表左偏)")
    # print(f"超額峰度 (Excess Kurtosis): {excess_kurtosis:.4f}  (>0 代表具有厚尾特徵)")
    print(f"峰度 (Kurtosis): {kurt:.4f}  (>3 代表具有厚尾特徵)")

    # =========================
    # 1. 建立 PQR coefficient table
    # =========================

    proxies = ["CEFD", "S", "NIPO", "RIPO", "PDND"]

    def flatten_loading(x):
        return np.asarray(x).reshape(-1)

    coef_table = pd.DataFrame(
        {
            "PQR_Vol_0.1": flatten_loading(loadings_vol01),
            "PQR_Vol_0.5": flatten_loading(loadings_vol05),
            "PQR_Vol_0.9": flatten_loading(loadings_vol09),
        },
        index=proxies
    )

    # transpose：讓 proxy 放橫的
    coef_table_T = coef_table.T

    return PQR_vol01, PQR_vol01_df, PQR_vol05_df, PQR_vol09, PQR_vol09_df, coef_table_T, corr_matrix, sentiment


def analyze_illiquidity_quantiles(
    BWvar, BWvar_o, PLS_logilliq_df, date_index, logilliq, orthogonalize,
):
    """Analyze illiquidity quantiles."""
    target = logilliq
    tau_target = 0.1

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    pqr = -PQR_result[0]
    # 要方向校正
    loadings_illiq01 = -PQR_result[1]
    PQR_illiq01 = pqr.copy()
    PQR_illiq01_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_illiq01'])

    # PQR[0]

    pqr = PQR_illiq01
    target = logilliq
    tau_target = 0.1

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    # X_reg = sm.add_constant(X_lag, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    target = logilliq
    tau_target = 0.5

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    pqr = -PQR_result[0]
    # 方向校正
    loadings_illiq05 = -PQR_result[1]
    PQR_illiq05 = pqr.copy()
    PQR_illiq05_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_illiq05'])

    # PQR[0]

    pqr = PQR_illiq05
    target = logilliq
    tau_target = 0.5

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    # X_reg = np.column_stack([y_lag, X_lag])
    # X_reg = sm.add_constant(X_reg, has_constant="add")
    #-------------只有單一期時-----------------
    X_reg = sm.add_constant(X_lag, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    # res_is = model_is.fit(q=tau_target)
    res_is = model_is.fit(q=tau_target, max_iter=5000, p_tol=1e-6)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    target = logilliq
    tau_target = 0.9

    if orthogonalize == 1:
        PQR_result = build_pqr_sentiment_aligned(BWvar_o, target, tau_target)
    else :
        PQR_result = build_pqr_sentiment_aligned(BWvar, target, tau_target)


    pqr = -PQR_result[0]
    # 方向校正
    loadings_illiq09 = -PQR_result[1]
    PQR_illiq09 = pqr.copy()
    PQR_illiq09_df = pd.DataFrame(pqr, index=date_index, columns=['PQR_illiq09'])

    # PQR[0]

    pqr = PQR_illiq09
    target = logilliq
    tau_target = 0.9

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    # y_lag = target[:-1] * 100
    X_lag = pqr[:-1]

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    # X_reg = sm.add_constant(X_lag, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    pqr01 = PQR_illiq01
    pqr05 = PQR_illiq05
    pqr09 = PQR_illiq09
    target = logilliq
    tau_target = 0.9

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    X_lag = np.column_stack([pqr01[:-1], pqr05[:-1], pqr09[:-1]])

    # 加入截距項 (alpha_0)
    X_reg = np.column_stack([y_lag, X_lag])
    X_reg = sm.add_constant(X_reg, has_constant="add")


    # ==========================================
    # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # ==========================================
    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())


    # 定義重大歷史事件的時間點與英文名稱 (避免 matplotlib 顯示亂碼)
    events = {
        '1971-08-15': 'Nixon Shock',
        '1973-10-15': 'First Oil Crisis',
        '1987-10-19': 'Black Monday',
        '1997-07-02': 'Asian Financial Crisis',
        '2000-03-10': 'Dot-com Bubble',
        '2008-09-15': 'Lehman Brothers Collapse',
        '2020-03-11': 'COVID-19 Crash',
        '2022-03-16': 'Fed Aggressive Rate Hikes'
    }

    # 稍微加寬圖表尺寸，讓標籤有更多空間顯示
    plt.figure(figsize=(16, 7))

    # 原始的折線圖
    plt.plot(PQR_illiq01_df, label="PQR_illiq01", linewidth=2)
    plt.plot(PQR_illiq05_df, label="PQR_illiq05", linewidth=2)
    plt.plot(PQR_illiq09_df, label="PQR_illiq09", linewidth=2)
    plt.plot(PLS_logilliq_df, label="PLS_logilliq", linestyle='--')

    # 迴圈畫出垂直線與加上文字標註
    # 設定 y 軸文字起始位置，請根據你實際資料的 Y 軸最高點 (約 4.0 左右) 微調
    y_pos = 3.8

    for date_str, event_name in events.items():
        # 將字串轉換為 datetime 物件，以對齊 X 軸的時間序列
        dt = pd.to_datetime(date_str)

        # 畫垂直線 (灰色、虛線、半透明)
        plt.axvline(x=dt, color='gray', linestyle=':', alpha=0.8, linewidth=1.5)

        # 標註英文文字 (旋轉 90 度避免擠在一起)
        plt.text(dt, y_pos, f' {event_name}', rotation=90, verticalalignment='top',
                 fontsize=11, color='black', alpha=0.9,
                 bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=1))

    plt.title('PQR illiq Time Series with Major Financial Events')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # print(f"Correlation between Huang and our result: {PQR_rx01_df['PQR_rx01'].corr(senti_H[col])}")

    sentiment = pd.DataFrame(index = PLS_logilliq_df.index)
    sentiment = pd.concat([PLS_logilliq_df, PQR_illiq01_df, PQR_illiq05_df, PQR_illiq09_df], axis = 1)

    # 計算相關係數矩陣
    corr_matrix = sentiment.corr()

    skewness = stats.skew(logilliq)
    kurt = stats.kurtosis(logilliq, fisher=False)


    print("=== log分illiq配統計檢定 ===")
    print(f"偏態 (Skewness): {skewness:.4f}  (<0 代表左偏)")
    # print(f"超額峰度 (Excess Kurtosis): {excess_kurtosis:.4f}  (>0 代表具有厚尾特徵)")
    print(f"峰度 (Kurtosis): {kurt:.4f}  (>3 代表具有厚尾特徵)")

    # =========================
    # 1. 建立 PQR coefficient table
    # =========================

    proxies = ["CEFD", "S", "NIPO", "RIPO", "PDND"]

    def flatten_loading(x):
        return np.asarray(x).reshape(-1)

    coef_table = pd.DataFrame(
        {
            "PQR_illiq_0.1": flatten_loading(loadings_illiq01),
            "PQR_illiq_0.5": flatten_loading(loadings_illiq05),
            "PQR_illiq_0.9": flatten_loading(loadings_illiq09),
        },
        index=proxies
    )

    # transpose：讓 proxy 放橫的
    coef_table_T = coef_table.T

    return PQR_illiq01, PQR_illiq01_df, PQR_illiq05_df, PQR_illiq09, PQR_illiq09_df, coef_table_T, corr_matrix, sentiment


def fit_return_quantile_models(
    PQR_illiq01, PQR_illiq09, PQR_rv01, PQR_rv09, PQR_rx01, PQR_rx05, PQR_rx09, PQR_vol01, PQR_vol09, target_R,
):
    """Fit return quantile models."""
    pqr01 = PQR_rx01
    pqr05 = PQR_rx05
    pqr09 = PQR_rx09
    target = target_R
    tau_target = 0.5
    # add pqr rv, vol, illiq 10%, 90% to the regression model
    # PQR_rv01, PQR_rv09, PQR_vol01, PQR_vol09, PQR_illiq01, PQR_illiq09

    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100
    # X_lag = np.column_stack([pqr01[:-1], pqr05[:-1], pqr09[:-1]])
    # X_lag = np.column_stack([pqr01[:-1], pqr09[:-1]])
    X_lag = np.column_stack([pqr01, pqr05, pqr09, PQR_rv01, PQR_rv09, PQR_vol01, PQR_vol09, PQR_illiq01, PQR_illiq09])
    # X_lag = np.column_stack([pqr01, pqr05, pqr09, PQR_illiq01, PQR_illiq09])
    # X_lag = np.column_stack([pqr01, pqr05, PQR_vol09, PQR_illiq01])
    X_lag = X_lag[:-1]  # Align with y_lag

    X_reg = np.column_stack([y_lag, X_lag])
    # X_reg = np.column_stack([X_lag])

    # add column Name ver =========================================================================
    # 1. 先用 Pandas 建立 DataFrame，並指定欄位名稱
    feature_names = ['y_lag', 'pqr01', 'pqr05', 'pqr09', 'PQR_rv01', 'PQR_rv09', 'PQR_vol01', 'PQR_vol09', 'PQR_illiq01', 'PQR_illiq09']
    # feature_names = ['pqr01', 'pqr05', 'PQR_vol09', 'PQR_illiq01']
    X_df = pd.DataFrame(X_reg, columns=feature_names)

    # 2. 加入截距項（此時 DataFrame 會保留欄位名稱，並自動多一欄 'const'）
    X_df = sm.add_constant(X_df, has_constant="add")

    # 3. 放入模型
    model_is = sm.QuantReg(y_lead, X_df)
    res_is = model_is.fit(q=tau_target)
    print(res_is.summary())



    # original =========================================================================
    # 加入截距項 (alpha_0)
    # X_reg = sm.add_constant(X_reg, has_constant="add")


    # # ==========================================
    # # 2. 配適分量迴歸 (In-Sample Predictive Regression)
    # # ==========================================
    # model_is = sm.QuantReg(y_lead, X_reg)

    # res_is = model_is.fit(q=tau_target)


    # print("\n=== Model Summary ===")
    # print(res_is.summary())

    target = target_R
    tau_target = 0.9


    # ==========================================
    # 1. 樣本對齊 (時間差一期: S_t 預測 y_{t+1})
    # ==========================================
    y_lead = target[1:] * 100

    y_lag = target[:-1] * 100

    X_reg = sm.add_constant(y_lag, has_constant="add")


    model_is = sm.QuantReg(y_lead, X_reg)

    res_is = model_is.fit(q=tau_target)


    print("\n=== Model Summary ===")
    print(res_is.summary())

    return res_is


def compare_factor_correlations(
    PLS_logilliq_df, PQR_illiq01_df, PQR_illiq05_df, PQR_illiq09_df, PQR_rv01_df, PQR_rv05_df, PQR_rv09_df, PQR_rx01_df, PQR_rx05_df, PQR_rx09_df, PQR_vol01_df, PQR_vol05_df, PQR_vol09_df,
):
    """Compare factor correlations."""
    sentiment = pd.DataFrame(index = PLS_logilliq_df.index)
    sentiment = pd.concat([PQR_rx01_df, PQR_rx05_df, PQR_rx09_df, PQR_rv01_df, PQR_rv05_df, PQR_rv09_df, PQR_vol01_df, PQR_vol05_df, PQR_vol09_df, PQR_illiq01_df, PQR_illiq05_df, PQR_illiq09_df], axis = 1)

    # 計算相關係數矩陣
    corr_matrix = sentiment.corr()

    return corr_matrix


def setup_oos(OS_date, et_date, orthogonalize):
    """Setup oos."""
    if orthogonalize == 0:
        print('The results are based on PLS that is not orthogonalized by macro variables')
    else:
        print('The results are based on PLS that is orthogonalized by macro variables')

    print(f"OOS is from {OS_date} to {et_date}")


def forecast_return_pls(
    BWvar, BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
):
    """Forecast return pls."""
    t_os_idx = np.where(tdate == OS_date)[0]
    if len(t_os_idx) == 0:
        raise ValueError("OS_date is not in tdate")
    t_os = int(t_os_idx[0])  # Python index


    T = target_R.shape[0]
    Ros_SENT_PLS = np.full(T, np.nan)
    Ros_bar      = np.full(T, np.nan)

    # ---- 逐月 OOS ----
    for t in range(t_os, T):   # t 為「要預測的月份」，只能用到 0..t-1 的資料

        R   = target_R[:t]             # (t,), indices 0,...,t-1
        bw1 = BWvar1[:t, :]            # (t, 3), indices 0,...,t-1
        mac1= Macro1[:t, :]            # (t, k1), indices 0,...,t-1
        bw2 = BWvar2[:t, :]            # (t, 2), indices 0,...,t-1
        mac2= Macro2[:t, :]            # (t, k2), indices 0,...,t-1

        # 正交化
        T_oos = R.shape[0]
        bw1_o = orthogonal(bw1, mac1, T_oos)
        bw2_o = orthogonal(bw2, mac2, T_oos)
        bw_o  = np.column_stack([bw1_o, bw2_o])   # (t-1, 5)
        bw    = BWvar[:t, :]      # (t-1, 5)

        # 兩步 PLS 指標（用至 t-1 的歷史）
        if orthogonalize == 1:
            PLS_SENT = pls2step(R, bw_o)   # (t-1,)
        else:
            PLS_SENT = pls2step(R, bw)     # (t-1,)

        PLS_SENT = np.asarray(PLS_SENT).reshape(-1)

        # forcast
        # 以 PLS_{1..t-2} fit R_{2..t-1}，再用當下的 [1, PLS_{t-1}] 做一步預測

        X = np.column_stack([np.ones(t-1), PLS_SENT[:t-1]])  # (t-2, 2)
        # X = np.column_stack([np.ones(t-2), PLS_SENT[:t-2]])  # chatGPT -> 跟 matlab 差一點點 corr = 0.9998

        y = R[1:t]                                         # (t-2,)
        # y = R[1:t-1]   # chatGPT -> 跟 matlab 差一點點 corr = 0.9998

        b = lstsq(X, y, rcond=None)[0]         # (2,)
        Ros_SENT_PLS[t] = np.array([1.0, PLS_SENT[t-1]]) @ b  # [1, PLS_{t-1}]

        Ros_bar[t] = np.mean(R) if R.size > 0 else np.nan



    # ---- 擷取 OOS 區間 做 R2oostest ----
    rvw_OS       = target_R[t_os:]      # 實際
    Ros_bar_OS   = Ros_bar[t_os:]       # 基準（樣本平均）
    Ros_SENT_OS  = Ros_SENT_PLS[t_os:]  # 模型


    R2oos, CSFE = R2oostest(rvw_OS, Ros_bar_OS, Ros_SENT_OS, nwlags=12)  # 月資料常用 12
    rows   = ['R2os(%)', 'p-value', 't-value']
    values = [R2oos[0], R2oos[1], R2oos[4]]
    print('PLS OOS result')
    print(pd.DataFrame({'rows': rows, 'values': values}))

    return CSFE, R2oos


def forecast_and_evaluate_quantiles(returns, dates, first_month, proxy1, proxy2,
                                    macro1, macro2, orthogonalize, tau, factors,
                                    additional_targets):
    """Run expanding quantile forecasting and evaluate against historical quantiles."""
    matches = np.flatnonzero(dates == first_month)
    if not matches.size:
        raise ValueError(f"OS_date {first_month} is not in tdate")
    start = int(matches[0])
    forecasts = np.full(len(returns), np.nan)
    historical = np.full(len(returns), np.nan)
    targets = {"rx": returns, **additional_targets}

    for t in range(start, len(returns)):
        relative_returns = returns[:t] * 100
        regressors = [relative_returns]
        if factors:
            first, second = proxy1[:t], proxy2[:t]
            if orthogonalize:
                first = orthogonal(first, macro1[:t], t)
                second = orthogonal(second, macro2[:t], t)
            proxies = np.column_stack((first, second))
            for measure, factor_tau in factors:
                if factor_tau is None:
                    factor = pls2step(returns[:t], proxies)
                else:
                    factor, _ = build_pqr_sentiment_aligned(proxies, targets[measure][:t], factor_tau)
                    if measure in {"rx", "illiq"}:
                        factor = -factor
                regressors.append(np.asarray(factor).reshape(-1))

        design = sm.add_constant(np.column_stack(regressors), has_constant="add")
        fitted = sm.QuantReg(relative_returns[1:], design[:-1]).fit(
            q=tau, max_iter=10000, p_tol=1e-8,
        )
        forecasts[t] = design[-1] @ fitted.params
        finite_history = relative_returns[np.isfinite(relative_returns)]
        if finite_history.size:
            historical[t] = np.quantile(finite_history, tau, method="inverted_cdf")

    realized = returns * 100
    valid = np.isfinite(realized) & np.isfinite(forecasts) & np.isfinite(historical)
    model_loss = quantile_loss(realized[valid] - forecasts[valid], tau)
    benchmark_loss = quantile_loss(realized[valid] - historical[valid], tau)
    r2 = 1 - model_loss.mean() / benchmark_loss.mean()
    dm_result = dm_west_quantile_test(model_loss, benchmark_loss, max_lag=0)
    stars = significance_stars(dm_result["p_value_one_sided"])
    print(f"tau = {tau:.2f}, OOS observations = {valid.sum()}")
    print(f"Model quantile loss = {model_loss.mean():.6f}")
    print(f"Historical quantile loss = {benchmark_loss.mean():.6f}")
    print(f"OOS quantile R² = {r2 * 100:.2f}%{stars}")
    print(f"DM/West statistic = {dm_result['test_statistic']:.4f}")
    print(f"One-sided p-value = {dm_result['p_value_one_sided']:.4f}")
    return r2, forecasts, dm_result


def forecast_full_pqr(
    BWvar1, BWvar2, Macro1, Macro2, OS_date, logilliq, logrv, logvol, orthogonalize, target_R, tdate,
):
    """Forecast and evaluate the full PQR model."""
    return forecast_and_evaluate_quantiles(
        target_R, tdate, OS_date, BWvar1, BWvar2, Macro1, Macro2, orthogonalize,
        0.9, [("rx", 0.1), ("rx", 0.5), ("rx", 0.9),
         ("rv", 0.1), ("rv", 0.9), ("vol", 0.1), ("vol", 0.9),
         ("illiq", 0.1), ("illiq", 0.9)], {"rv": logrv, "vol": logvol, "illiq": logilliq},
    )


def forecast_pls_quantiles(
    BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
):
    """Forecast and evaluate the PLS-based quantile model."""
    return forecast_and_evaluate_quantiles(
        target_R, tdate, OS_date, BWvar1, BWvar2, Macro1, Macro2, orthogonalize,
        0.9, [("rx", None)], {},
    )


def forecast_pqr_upper_tail_factor(
    BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
):
    """Forecast and evaluate the PQR upper-tail factor model."""
    return forecast_and_evaluate_quantiles(
        target_R, tdate, OS_date, BWvar1, BWvar2, Macro1, Macro2, orthogonalize,
        0.9, [("rx", 0.9)], {},
    )


def forecast_lagged_return_quantiles(
    BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
):
    """Forecast and evaluate the lagged return quantiles model."""
    return forecast_and_evaluate_quantiles(
        target_R, tdate, OS_date, BWvar1, BWvar2, Macro1, Macro2, orthogonalize,
        0.9, [], {},
    )


def forecast_selected_pqr(
    BWvar1, BWvar2, Macro1, Macro2, OS_date, logilliq, orthogonalize, target_R, tdate,
):
    """Forecast and evaluate the selected PQR model."""
    return forecast_and_evaluate_quantiles(
        target_R, tdate, OS_date, BWvar1, BWvar2, Macro1, Macro2, orthogonalize,
        0.9, [("rx", 0.1), ("rx", 0.9), ("illiq", 0.9)], {"illiq": logilliq},
    )


def build_encompassing_forecasts(
    BWvar, BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
):
    """Build encompassing forecasts."""
    # =========================================================
    # CQFE Step 1: construct matched PQR and PLS OOS forecasts
    # Target quantile: tau = 0.10
    # Existing notebook objects used:
    # target_R, tdate, OS_date, BWvar1, BWvar2, BWvar,
    # Macro1, Macro2, orthogonalize, orthogonal,
    # build_pqr_sentiment_aligned, pls2step, sm
    # =========================================================

    tau_cqfe = 0.10

    t_os_idx_cqfe = np.where(tdate == OS_date)[0]
    if len(t_os_idx_cqfe) == 0:
        raise ValueError("OS_date is not in tdate")

    t_os_cqfe = int(t_os_idx_cqfe[0])
    T_cqfe = target_R.shape[0]

    # Keep separate names: existing cells repeatedly overwrite Ros_SENT_PQR.
    Ros_CQFE_PQR = np.full(T_cqfe, np.nan)
    Ros_CQFE_PLS = np.full(T_cqfe, np.nan)
    Ros_CQFE_HIST = np.full(T_cqfe, np.nan)


    def cqfe_one_step_quantile_forecast(R, sentiment, tau):
        """Estimate Q_tau(R_s | R_{s-1}, S_{s-1}) and forecast the next month."""

        y_train = R[1:] * 100

        X_train = np.column_stack([
            R[:-1] * 100,
            sentiment[:-1],
        ])
        X_train = sm.add_constant(X_train, has_constant="add")

        fitted = sm.QuantReg(y_train, X_train).fit(
            q=tau,
            max_iter=10000,
            p_tol=1e-8,
        )

        X_new = np.array([
            1.0,
            R[-1] * 100,
            sentiment[-1],
        ])

        return float(X_new @ fitted.params)


    for t in range(t_os_cqfe, T_cqfe):

        # Information available through t-1
        R = target_R[:t]

        bw1 = BWvar1[:t, :]
        mac1 = Macro1[:t, :]

        bw2 = BWvar2[:t, :]
        mac2 = Macro2[:t, :]

        T_oos = R.shape[0]

        # Apply exactly the same recursive orthogonalization as the existing OOS code.
        bw1_o = orthogonal(bw1, mac1, T_oos)
        bw2_o = orthogonal(bw2, mac2, T_oos)

        bw_o = np.column_stack([bw1_o, bw2_o])
        bw = BWvar[:t, :]

        BW_oos = bw_o if orthogonalize == 1 else bw

        # Return-aligned PQR sentiment at tau = 0.10
        PQR_SENT_01 = -build_pqr_sentiment_aligned(
            BW_oos,
            R,
            tau=tau_cqfe,
        )[0]

        # Return-aligned PLS sentiment, following the existing recursive PLS code.
        PLS_SENT = pls2step(R, BW_oos)
        PLS_SENT = np.asarray(PLS_SENT).reshape(-1)

        Ros_CQFE_PQR[t] = cqfe_one_step_quantile_forecast(
            R,
            PQR_SENT_01,
            tau_cqfe,
        )

        Ros_CQFE_PLS[t] = cqfe_one_step_quantile_forecast(
            R,
            PLS_SENT,
            tau_cqfe,
        )

        # Recursive historical unconditional quantile benchmark
        R_hist = R[np.isfinite(R)] * 100
        Ros_CQFE_HIST[t] = np.quantile(
            R_hist,
            tau_cqfe,
            method="inverted_cdf",
        )

        if (t - t_os_cqfe + 1) % 50 == 0:
            print(
                f"Completed {t - t_os_cqfe + 1} / "
                f"{T_cqfe - t_os_cqfe} OOS forecasts"
            )


    R_CQFE_REALIZED = target_R * 100

    valid_cqfe = (
        (np.arange(T_cqfe) >= t_os_cqfe)
        & np.isfinite(R_CQFE_REALIZED)
        & np.isfinite(Ros_CQFE_PQR)
        & np.isfinite(Ros_CQFE_PLS)
        & np.isfinite(Ros_CQFE_HIST)
    )

    if valid_cqfe.sum() < 30:
        raise ValueError("Fewer than 30 common OOS forecasts are available.")

    cqfe_dates = pd.to_datetime(
        pd.Series(tdate[valid_cqfe]).astype(str),
        format="%Y%m",
    )

    cqfe_oos = pd.DataFrame({
        "Date": cqfe_dates.to_numpy(),
        "Realized_R": R_CQFE_REALIZED[valid_cqfe],
        "PQR_q01": Ros_CQFE_PQR[valid_cqfe],
        "PLS_q01": Ros_CQFE_PLS[valid_cqfe],
        "Historical_q01": Ros_CQFE_HIST[valid_cqfe],
    }).set_index("Date")

    print(f"Common OOS observations = {len(cqfe_oos)}")
    print(cqfe_oos.head())

    return cqfe_oos, tau_cqfe


def test_forecast_encompassing(cqfe_oos, tau_cqfe):
    """Test forecast encompassing."""
    # =========================================================
    # CQFE Step 2: bidirectional encompassing tests
    # =========================================================

    from scipy.stats import chi2

    CQFE_ALPHA = 0.05
    CQFE_USE_BLOCK_BOOTSTRAP = True
    CQFE_BOOTSTRAP_REPLICATIONS = 499
    CQFE_BLOCK_LENGTH = 6
    CQFE_RANDOM_SEED = 2026


    def cqfe_check_loss(realized, forecast, tau):
        error = np.asarray(realized) - np.asarray(forecast)
        return error * (tau - (error < 0).astype(float))


    def cqfe_moving_block_indices(n, block_length, rng):
        number_of_blocks = int(np.ceil(n / block_length))
        starts = rng.integers(
            0,
            n - block_length + 1,
            size=number_of_blocks,
        )
        indices = np.concatenate([
            np.arange(start, start + block_length)
            for start in starts
        ])
        return indices[:n]


    def cqfe_bootstrap_covariance(
        y,
        X,
        tau,
        replications=499,
        block_length=6,
        seed=2026,
    ):
        rng = np.random.default_rng(seed)
        y = np.asarray(y, dtype=float)
        X = np.asarray(X, dtype=float)
        n = len(y)

        bootstrap_parameters = []

        for _ in range(replications):
            idx = cqfe_moving_block_indices(
                n,
                block_length,
                rng,
            )

            try:
                fitted = sm.QuantReg(
                    y[idx],
                    X[idx, :],
                ).fit(
                    q=tau,
                    max_iter=5000,
                    p_tol=1e-7,
                )

                params = np.asarray(fitted.params)

                if np.isfinite(params).all():
                    bootstrap_parameters.append(params)

            except Exception:
                pass

        bootstrap_parameters = np.asarray(bootstrap_parameters)

        if len(bootstrap_parameters) < replications * 0.80:
            raise RuntimeError(
                "Too few successful bootstrap replications. "
                "Set CQFE_USE_BLOCK_BOOTSTRAP = False for the preliminary result."
            )

        print(
            "Successful bootstrap replications = "
            f"{len(bootstrap_parameters)} / {replications}"
        )

        return np.cov(bootstrap_parameters, rowvar=False)


    def cqfe_wald_test(parameters, covariance, R, r):
        parameters = np.asarray(parameters, dtype=float)
        covariance = np.asarray(covariance, dtype=float)
        R = np.atleast_2d(np.asarray(R, dtype=float))
        r = np.atleast_1d(np.asarray(r, dtype=float))

        difference = R @ parameters - r
        restriction_covariance = R @ covariance @ R.T

        statistic = float(
            difference.T
            @ np.linalg.pinv(restriction_covariance)
            @ difference
        )

        degrees_of_freedom = int(np.linalg.matrix_rank(R))
        p_value = float(chi2.sf(statistic, degrees_of_freedom))

        return {
            "Wald statistic": statistic,
            "df": degrees_of_freedom,
            "p-value": p_value,
            "Reject at 5%": p_value < CQFE_ALPHA,
        }


    # ---------------------------------------------------------
    # Estimate the optimal linear combination by quantile regression
    # ---------------------------------------------------------

    y_cqfe = cqfe_oos["Realized_R"].to_numpy()

    X_cqfe = pd.DataFrame({
        "const": 1.0,
        "PQR_q01": cqfe_oos["PQR_q01"].to_numpy(),
        "PLS_q01": cqfe_oos["PLS_q01"].to_numpy(),
    })

    cqfe_result = sm.QuantReg(
        y_cqfe,
        X_cqfe,
    ).fit(
        q=tau_cqfe,
        vcov="robust",
        max_iter=10000,
        p_tol=1e-8,
    )

    cqfe_parameters = np.asarray(cqfe_result.params)

    if CQFE_USE_BLOCK_BOOTSTRAP:
        cqfe_covariance = cqfe_bootstrap_covariance(
            y=y_cqfe,
            X=X_cqfe.to_numpy(),
            tau=tau_cqfe,
            replications=CQFE_BOOTSTRAP_REPLICATIONS,
            block_length=CQFE_BLOCK_LENGTH,
            seed=CQFE_RANDOM_SEED,
        )
        cqfe_inference_method = (
            "moving-block bootstrap covariance "
            f"(B={CQFE_BOOTSTRAP_REPLICATIONS}, "
            f"L={CQFE_BLOCK_LENGTH})"
        )
    else:
        cqfe_covariance = np.asarray(cqfe_result.cov_params())
        cqfe_inference_method = "quantile-regression robust covariance"


    # ---------------------------------------------------------
    # Directional strict encompassing tests
    # Parameter order: const, PQR_q01, PLS_q01
    # ---------------------------------------------------------

    test_pqr_encompasses_pls = cqfe_wald_test(
        cqfe_parameters,
        cqfe_covariance,
        R=np.eye(3),
        r=np.array([0.0, 1.0, 0.0]),
    )

    test_pls_encompasses_pqr = cqfe_wald_test(
        cqfe_parameters,
        cqfe_covariance,
        R=np.eye(3),
        r=np.array([0.0, 0.0, 1.0]),
    )


    # Supplementary incremental-information restrictions
    test_no_incremental_pls = cqfe_wald_test(
        cqfe_parameters,
        cqfe_covariance,
        R=np.array([[0.0, 0.0, 1.0]]),
        r=np.array([0.0]),
    )

    test_no_incremental_pqr = cqfe_wald_test(
        cqfe_parameters,
        cqfe_covariance,
        R=np.array([[0.0, 1.0, 0.0]]),
        r=np.array([0.0]),
    )

    cqfe_test_results = pd.DataFrame.from_dict({
        "PQR encompasses PLS": test_pqr_encompasses_pls,
        "PLS encompasses PQR": test_pls_encompasses_pqr,
        "PLS adds no information given PQR": test_no_incremental_pls,
        "PQR adds no information given PLS": test_no_incremental_pqr,
    }, orient="index")


    # ---------------------------------------------------------
    # Check-loss and OOS Quantile R-squared comparison
    # ---------------------------------------------------------

    q_pqr_cqfe = cqfe_oos["PQR_q01"].to_numpy()
    q_pls_cqfe = cqfe_oos["PLS_q01"].to_numpy()
    q_hist_cqfe = cqfe_oos["Historical_q01"].to_numpy()
    q_combined_cqfe = X_cqfe.to_numpy() @ cqfe_parameters

    mean_loss_pqr_cqfe = np.mean(
        cqfe_check_loss(y_cqfe, q_pqr_cqfe, tau_cqfe)
    )
    mean_loss_pls_cqfe = np.mean(
        cqfe_check_loss(y_cqfe, q_pls_cqfe, tau_cqfe)
    )
    mean_loss_hist_cqfe = np.mean(
        cqfe_check_loss(y_cqfe, q_hist_cqfe, tau_cqfe)
    )
    mean_loss_combined_cqfe = np.mean(
        cqfe_check_loss(y_cqfe, q_combined_cqfe, tau_cqfe)
    )

    R2_OOS_CQFE_PQR = 1 - mean_loss_pqr_cqfe / mean_loss_hist_cqfe
    R2_OOS_CQFE_PLS = 1 - mean_loss_pls_cqfe / mean_loss_hist_cqfe

    cqfe_performance = pd.DataFrame({
        "Forecast": [
            "PQR",
            "PLS",
            "CQFE fitted combination",
            "Historical quantile",
        ],
        "Mean check loss": [
            mean_loss_pqr_cqfe,
            mean_loss_pls_cqfe,
            mean_loss_combined_cqfe,
            mean_loss_hist_cqfe,
        ],
        "OOS Quantile R2 (%)": [
            100 * R2_OOS_CQFE_PQR,
            100 * R2_OOS_CQFE_PLS,
            np.nan,
            0.0,
        ],
    })


    # ---------------------------------------------------------
    # Automatic interpretation
    # ---------------------------------------------------------

    p_pqr_encompasses = test_pqr_encompasses_pls["p-value"]
    p_pls_encompasses = test_pls_encompasses_pqr["p-value"]

    reject_pqr_encompasses = p_pqr_encompasses < CQFE_ALPHA
    reject_pls_encompasses = p_pls_encompasses < CQFE_ALPHA

    if reject_pqr_encompasses and reject_pls_encompasses:
        cqfe_conclusion = (
            "Both directional encompassing nulls are rejected. "
            "Neither forecast encompasses the other, consistent with "
            "complementary lower-tail predictive information."
        )
    elif reject_pqr_encompasses and not reject_pls_encompasses:
        cqfe_conclusion = (
            "PQR encompassing PLS is rejected, whereas PLS encompassing PQR "
            "is not rejected. The evidence favors PLS informational dominance."
        )
    elif not reject_pqr_encompasses and reject_pls_encompasses:
        cqfe_conclusion = (
            "PLS encompassing PQR is rejected, whereas PQR encompassing PLS "
            "is not rejected. PQR contains incremental lower-tail information."
        )
    else:
        cqfe_conclusion = (
            "Neither directional encompassing null is rejected. "
            "The forecasts appear informationally overlapping, although low "
            "test power cannot be ruled out."
        )


    print(cqfe_result.summary())
    print(f"\nInference method: {cqfe_inference_method}")

    print("\n=== Forecast performance ===")
    print(cqfe_performance.round(4))

    print("\n=== Bidirectional CQFE results ===")
    print(cqfe_test_results.round(4))

    print("\n=== Slide-ready conclusion ===")
    print(
        f"PQR encompasses PLS: p = {p_pqr_encompasses:.4f}\n"
        f"PLS encompasses PQR: p = {p_pls_encompasses:.4f}\n"
        f"PQR OOS Quantile R2 = {100 * R2_OOS_CQFE_PQR:.2f}%\n"
        f"PLS OOS Quantile R2 = {100 * R2_OOS_CQFE_PLS:.2f}%\n"
        f"Conclusion: {cqfe_conclusion}"
    )

    return cqfe_conclusion, cqfe_performance, cqfe_test_results


def main(data_dir="data", *, OS_date=198507, orthogonalize=True):
    """Run the analysis and return results grouped by step."""
    data_dir = Path(data_dir)
    st_date, et_date = 196507, 202312
    results = {}

    logRx, logilliq, logrv, logvol, tdate = load_market_data(data_dir, et_date, st_date)
    Macro1, Macro2, cefd, nipo, pdnd, ripo, s = load_sentiment_proxies(data_dir, et_date)
    col, date_index, senti_H = load_huang_reference(data_dir, et_date, st_date)
    (
        BWvar, BWvar1, BWvar2, BWvar_o, PLS_all_df, PLS_logilliq_df, PLS_logrv_df, PLS_logrx_df, PLS_logvol_df, target_R,
    ) = fit_reference_pls(
        Macro1, Macro2, cefd, date_index, logRx, logilliq, logrv, logvol, nipo, orthogonalize, pdnd, ripo, s,
    )
    results["fit_reference_pls"] = {
        "PLS_all_df": PLS_all_df,
    }
    (
        PQR_rx01, PQR_rx01_df, PQR_rx05, PQR_rx05_df, PQR_rx09, PQR_rx09_df, coef_table_T, corr_matrix, sentiment,
    ) = analyze_return_quantiles(
        BWvar, BWvar_o, PLS_logrx_df, col, date_index, orthogonalize, senti_H, target_R,
    )
    results["analyze_return_quantiles"] = {
        "sentiment": sentiment,
        "corr_matrix": corr_matrix,
        "coef_table_T": coef_table_T,
    }
    (
        PQR_rv01, PQR_rv01_df, PQR_rv05_df, PQR_rv09, PQR_rv09_df, coef_table_T, corr_matrix, sentiment,
    ) = analyze_rv_quantiles(BWvar, BWvar_o, PLS_logrv_df, date_index, logrv, orthogonalize)
    results["analyze_rv_quantiles"] = {
        "sentiment": sentiment,
        "corr_matrix": corr_matrix,
        "coef_table_T": coef_table_T,
    }
    (
        PQR_vol01, PQR_vol01_df, PQR_vol05_df, PQR_vol09, PQR_vol09_df, coef_table_T, corr_matrix, sentiment,
    ) = analyze_volume_quantiles(
        BWvar, BWvar_o, PLS_logvol_df, date_index, logvol, orthogonalize,
    )
    results["analyze_volume_quantiles"] = {
        "sentiment": sentiment,
        "corr_matrix": corr_matrix,
        "coef_table_T": coef_table_T,
    }
    (
        PQR_illiq01, PQR_illiq01_df, PQR_illiq05_df, PQR_illiq09, PQR_illiq09_df, coef_table_T, corr_matrix, sentiment,
    ) = analyze_illiquidity_quantiles(
        BWvar, BWvar_o, PLS_logilliq_df, date_index, logilliq, orthogonalize,
    )
    results["analyze_illiquidity_quantiles"] = {
        "sentiment": sentiment,
        "corr_matrix": corr_matrix,
        "coef_table_T": coef_table_T,
    }
    res_is = fit_return_quantile_models(
        PQR_illiq01, PQR_illiq09, PQR_rv01, PQR_rv09, PQR_rx01, PQR_rx05, PQR_rx09, PQR_vol01, PQR_vol09, target_R,
    )
    results["fit_return_quantile_models"] = {
        "res_is": res_is,
    }
    corr_matrix = compare_factor_correlations(
        PLS_logilliq_df, PQR_illiq01_df, PQR_illiq05_df, PQR_illiq09_df, PQR_rv01_df, PQR_rv05_df, PQR_rv09_df, PQR_rx01_df, PQR_rx05_df, PQR_rx09_df, PQR_vol01_df, PQR_vol05_df, PQR_vol09_df,
    )
    results["compare_factor_correlations"] = {
        "corr_matrix": corr_matrix,
    }
    setup_oos(OS_date, et_date, orthogonalize)
    CSFE, R2oos = forecast_return_pls(
        BWvar, BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
    )
    results["forecast_return_pls"] = {
        "R2oos": R2oos,
        "CSFE": CSFE,
    }
    R2_OOS, Ros_SENT_PQR, dm_result = forecast_full_pqr(
        BWvar1, BWvar2, Macro1, Macro2, OS_date, logilliq, logrv, logvol, orthogonalize, target_R, tdate,
    )
    results["forecast_full_pqr"] = {
        "Ros_SENT_PQR": Ros_SENT_PQR,
        "R2_OOS": R2_OOS,
        "dm_result": dm_result,
    }
    R2_OOS, Ros_SENT_PQR, dm_result = forecast_pls_quantiles(
        BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
    )
    results["forecast_pls_quantiles"] = {
        "Ros_SENT_PQR": Ros_SENT_PQR,
        "R2_OOS": R2_OOS,
        "dm_result": dm_result,
    }
    R2_OOS, Ros_SENT_PQR, dm_result = forecast_pqr_upper_tail_factor(
        BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
    )
    results["forecast_pqr_upper_tail_factor"] = {
        "Ros_SENT_PQR": Ros_SENT_PQR,
        "R2_OOS": R2_OOS,
        "dm_result": dm_result,
    }
    R2_OOS, Ros_SENT_PQR, dm_result = forecast_lagged_return_quantiles(
        BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
    )
    results["forecast_lagged_return_quantiles"] = {
        "Ros_SENT_PQR": Ros_SENT_PQR,
        "R2_OOS": R2_OOS,
        "dm_result": dm_result,
    }
    R2_OOS, Ros_SENT_PQR, dm_result = forecast_selected_pqr(
        BWvar1, BWvar2, Macro1, Macro2, OS_date, logilliq, orthogonalize, target_R, tdate,
    )
    results["forecast_selected_pqr"] = {
        "Ros_SENT_PQR": Ros_SENT_PQR,
        "R2_OOS": R2_OOS,
        "dm_result": dm_result,
    }
    cqfe_oos, tau_cqfe = build_encompassing_forecasts(
        BWvar, BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
    )
    results["build_encompassing_forecasts"] = {
        "cqfe_oos": cqfe_oos,
    }
    cqfe_conclusion, cqfe_performance, cqfe_test_results = test_forecast_encompassing(cqfe_oos, tau_cqfe)
    results["test_forecast_encompassing"] = {
        "cqfe_performance": cqfe_performance,
        "cqfe_test_results": cqfe_test_results,
        "cqfe_conclusion": cqfe_conclusion,
    }

    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="Folder containing the Excel files")
    parser.add_argument("--oos-date", type=int, default=198507, help="First OOS month (YYYYMM)")
    parser.add_argument("--raw-proxies", action="store_true", help="Use raw sentiment proxies")
    args = parser.parse_args()
    main(
        data_dir=args.data_dir, OS_date=args.oos_date,
        orthogonalize=not args.raw_proxies,
    )
