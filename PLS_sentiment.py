"""PLS sentiment analysis refactored from the source notebook.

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
import seaborn as sns
import statsmodels.api as sm
from numpy.linalg import lstsq

from QIUmodule1 import pls2step, R2oostest, orthogonal, pca2stage, olsnw_sm


def download_vix():
    """Download the optional VIX comparison series from Yahoo Finance."""
    import yfinance as yf

    close = yf.download(
        "^VIX", start="1965-07-01", end="2020-12-31",
        interval="1mo", auto_adjust=True,
    )["Close"]
    if isinstance(close, pd.DataFrame):
        return close.rename(columns={"^VIX": "VIX"})
    return close.rename("VIX").to_frame()


def load_market_data(data_dir, et_date, st_date):
    """Load market data."""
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
    Rx = SPvw - Rf                          # for portfolio allocation

    return Rf, Rx, logRx, logilliq, logrv, logvol, tdate


def load_sentiment_proxies(data_dir, et_date):
    """Load sentiment proxies."""
    # cefd被我動了手腳fillna(0)


    # 參數與讀檔
    file_path = data_dir / "SENTIMENT.xlsx"
    BW = pd.read_excel(file_path, sheet_name="DATA", header=None, skiprows=2)

    # 日期欄（YYYYMM）轉數值並篩選 196307 ~ et_date
    tt = (BW.iloc[:, 0] >= 196307) & (BW.iloc[:, 0] <= et_date)
    BW = BW.loc[tt].copy()


    # 將會用到的欄位先轉成數值
    for c in [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]:
        BW[c] = pd.to_numeric(BW[c], errors="coerce")

    T = len(BW)

    # === year-to-year 宏觀成長 (12期 YoY) ===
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
    cefdBW = -BW.iloc[:, 6].fillna(0)   # 不合法，但反正cefd最後前12期也不會用到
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
    BWvarAll = np.column_stack([pdnd, ripo, nipo, cefdBW, s])
    cefd   = cefd[24:]          # 25:end
    s      = s[24:]             # 25:end
    nipo   = nipo[24:]          # 25:end
    Macro1 = Macro[24:, :]      # 25:end, :

    # === t-12 的使用（對齊到 13:end-12）===
    pdnd   = pdnd[12:-12]       # 13:end-12
    ripo   = ripo[12:-12]       # 13:end-12
    Macro2 = Macro[12:-12, :]   # 13:end-12, :

    return BWvarAll, Macro, Macro1, Macro2, cefd, nipo, pdnd, ripo, s


def fit_return_pls(Macro1, Macro2, cefd, logRx, nipo, orthogonalize, pdnd, ripo, s):
    """Fit return pls."""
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


    if orthogonalize == 1:
        PLS = pls2step(target_R,BWvar_o)
    else :
        PLS = pls2step(target_R,BWvar)


    PLS = -PLS



    # following Huang's Matlab Code
    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(target_R[1:]*100, PLS[:-1], 1, 1)
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta', 't_beta', 'beta_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)


    # result check V

    # python statsmodels.api
    X_reg = sm.add_constant(PLS[:-1], has_constant="add")
    model = sm.OLS(target_R[1:]*100, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())

    y_reg = target_R[1:]*100
    x1 = target_R[:-1]*100
    x2 = PLS[:-1]
    X_reg = np.column_stack([x1, x2])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())
    print(res.rsquared*100, res.rsquared_adj*100)

    return PLS, target_R


def compare_huang_index(PLS, data_dir, et_date, st_date):
    """Compare huang index."""
    senti_H = pd.read_excel(data_dir / "pls_sentiment_indices_2023_ (1).xlsx", index_col=0).dropna()

    col = 'PLS_SENT othogonalized (to macro econ vars)'
    senti_H.index = pd.to_datetime(senti_H.index.astype(str), format="%Y%m")

    st = pd.to_datetime(str(st_date), format="%Y%m")
    et = pd.to_datetime(str(et_date), format="%Y%m")
    date_index = pd.date_range(start=st, end=et, freq='MS')

    PLS_df = pd.DataFrame(PLS, index=date_index, columns=['PLS'])

    plt.figure(figsize=(14, 6))
    plt.plot(PLS_df, label = "our result",  linewidth=2)
    plt.plot(senti_H[col], label = "Huang", linestyle='--')
    plt.title('PLS Time Series')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    corr = PLS_df['PLS'].corr(senti_H[col])
    print(f"Correlation between Huang and our result: {corr}")

    return PLS_df, corr, date_index, et, st


def fit_pca(BWvarAll, Macro, date_index, orthogonalize, target_R):
    """Fit pca."""
    T = BWvarAll.shape[0]

    BWall1 = BWvarAll[24:, :]
    Macro1 = Macro[24:, :]      # 25:end, : (curr)
    T = BWall1.shape[0]
    BWall1_o = orthogonal(BWall1, Macro1, T)

    BWall2 = BWvarAll[12:-12, :]
    Macro2 = Macro[12:-12, :]   # 13:end-12, : (lag)
    T = BWall2.shape[0]
    BWall2_o = orthogonal(BWall2, Macro2, T)

    BWall_o = np.column_stack([BWall1_o, BWall2_o])
    BWall = np.column_stack([BWall1, BWall2])

    if orthogonalize == 1:
        PCABW = pca2stage(BWall_o)
    else :
        PCABW = pca2stage(BWall)

    # PCABW = -PCABW

    PCA_df = pd.DataFrame(PCABW, index=date_index, columns=['PCA'])


    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(target_R[1:]*100, PCABW[:-1], 1, 1)
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta', 't_beta', 'beta_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)


    X_reg = sm.add_constant(PCABW[:-1], has_constant="add")
    model = sm.OLS(target_R[1:]*100, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())
    print(float(res.rsquared_adj)*100)



    y_reg = target_R[1:]*100
    x1 = target_R[:-1]*100
    x2 = PCABW[:-1]
    X_reg = np.column_stack([x1, x2])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())
    print(res.rsquared*100, res.rsquared_adj*100)

    return BWall1, BWall2, InSampleResult, Macro1, Macro2, PCABW, PCA_df


def compare_baker_wurgler_index(PCA_df, PLS_df, data_dir, et, st):
    """Compare baker wurgler index."""
    # confirm with BW
    # 20250822 corr = 0.9686
    wurgler = pd.read_excel(data_dir / "SENTIMENT.xlsx", sheet_name = 'DATA', index_col = 0, skiprows = 1)
    wurgler.index = pd.to_datetime(wurgler.index, format='%Y%m')
    PCA_BW = wurgler[st:et]['SENT_ORTH']

    plt.figure(figsize=(14, 6))
    plt.plot(PCA_df['PCA'], label = "PCABW(H data)", linewidth=2)
    plt.plot(PCA_BW, label = "PCA_BW", linestyle='--')

    plt.title('PCA Time Series')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    print(f"Correlation between BW PCA and Hdata PCA: {PCA_BW.corr(PCA_df['PCA'])}")

    plt.figure(figsize=(14, 6))
    plt.plot(PLS_df, label = "our PLS result",  linewidth=2)
    plt.plot(PCA_BW, label = "PCA_BW", linestyle='--')
    plt.title('PLS Time Series')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    print(f'Correlation between Huang and PCA_BW: {PLS_df['PLS'].corr(PCA_BW)}')

    plt.figure(figsize=(14, 6))
    plt.plot(PLS_df['PLS'], label = "our PLS result",  linewidth=2)
    plt.plot(PCA_df['PCA'], label = "PCABW(H data)", linewidth=2)
    plt.title('PLS vs PCA Time Series')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    print(f'Correlation between Huang and our PCA: {PLS_df['PLS'].corr(PCA_df['PCA'])}')


def fit_rv_pls(
    Macro1, Macro2, PCABW, PCA_df, cefd, date_index, logRx, logrv, nipo, orthogonalize, pdnd, ripo, s,
):
    """Fit rv pls."""
    target_R = np.asarray(logRx).reshape(-1)
    based = np.asarray(logrv).reshape(-1)
    T = target_R.shape[0]

    BWvar1 = np.column_stack([cefd, s, nipo])
    BWvar1_o = orthogonal(BWvar1, Macro1, T)

    BWvar2 = np.column_stack([pdnd, ripo])
    BWvar2_o = orthogonal(BWvar2, Macro2, T)

    BWvar_o = np.column_stack([BWvar1_o, BWvar2_o])
    BWvar = np.column_stack([BWvar1, BWvar2])


    if orthogonalize == 1:
        PLSbased = pls2step(based,BWvar_o)
    else :
        PLSbased = pls2step(based,BWvar)


    # PLSbased = -PLSbased

    logrv_df = pd.DataFrame(PLSbased, index=date_index, columns=['LogRV'])


    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(based[1:]*100, PLSbased[:-1], 1, 1)
    # Although using $lag=1 here, we prefer
    # lags=12 as BW proxies use the past 12-month values
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta', 't_beta', 'beta_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)


    y_reg = based[1:]*100
    x2 = PLSbased[:-1]
    X_reg = sm.add_constant(x2, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())



    y_reg = based[1:]*100
    x1 = based[:-1]*100
    x2 = PLSbased[:-1]
    X_reg = np.column_stack([x1, x2])

    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(y_reg, X_reg, 1, 1)
    # Although using $lag=1 here, we prefer
    # lags=12 as BW proxies use the past 12-month values
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta1', 't_beta1', 'beta1_pvalue', 'beta2', 't_beta2', 'beta2_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], b[2], tstat[2], pval[2], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)

    y_reg = based[1:]*100
    x1 = based[:-1]*100
    x2 = PLSbased[:-1]
    X_reg = np.column_stack([x1, x2])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())

    print('----------------------------------------------------------------------------------')
    print('----                                  PCA                                     ----')
    print('----------------------------------------------------------------------------------')


    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(based[1:]*100, PCABW[:-1], 1, 1)
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta', 't_beta', 'beta_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)


    X_reg = sm.add_constant(PCABW[:-1], has_constant="add")
    model = sm.OLS(based[1:]*100, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())
    print(float(res.rsquared_adj)*100)



    y_reg = based[1:]*100
    x1 = based[:-1]*100
    x2 = PCABW[:-1]
    X_reg = np.column_stack([x1, x2])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())
    print(res.rsquared*100, res.rsquared_adj*100)

    y_reg = based[1:]*100
    x1 = based[:-1]*100
    # x2 = PLSbased[:-1]
    X_reg = np.column_stack([x1])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())

    plt.figure(figsize=(14, 6))
    # plt.plot(PLS_df, label = "our PLS result",  linewidth=2)
    plt.plot(PCA_df['PCA'], label = "PCABW(H data)", linewidth=2)
    plt.plot(logrv_df, label = "LogRV", linewidth=2)
    plt.title('PLS vs PCA Time Series')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    print(f'Correlation between LogRV and our PCA: {logrv_df['LogRV'].corr(PCA_df['PCA'])}')

    return logrv_df, target_R


def fit_volume_pls(
    Macro1, Macro2, PCABW, PCA_df, cefd, date_index, logvol, nipo, orthogonalize, pdnd, ripo, s,
):
    """Fit volume pls."""
    # logvol
    # target_R = np.asarray(logRx).reshape(-1)
    based = np.asarray(logvol).reshape(-1)
    # T = target_R.shape[0]
    T = based.shape[0]

    BWvar1 = np.column_stack([cefd, s, nipo])
    BWvar1_o = orthogonal(BWvar1, Macro1, T)

    BWvar2 = np.column_stack([pdnd, ripo])
    BWvar2_o = orthogonal(BWvar2, Macro2, T)

    BWvar_o = np.column_stack([BWvar1_o, BWvar2_o])
    BWvar = np.column_stack([BWvar1, BWvar2])


    if orthogonalize == 1:
        PLSbased = pls2step(based,BWvar_o)
    else :
        PLSbased = pls2step(based,BWvar)


    # PLSbased = -PLSbased

    logvol_df = pd.DataFrame(PLSbased, index=date_index, columns=['LogVol'])


    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(based[1:]*100, PLSbased[:-1], 1, 1)
    # Although using $lag=1 here, we prefer
    # lags=12 as BW proxies use the past 12-month values
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta', 't_beta', 'beta_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)


    y_reg = based[1:]*100
    x2 = PLSbased[:-1]
    X_reg = sm.add_constant(x2, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())


    y_reg = based[1:]*100
    x1 = based[:-1]*100
    x2 = PLSbased[:-1]
    X_reg = np.column_stack([x1, x2])

    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(y_reg, X_reg, 1, 1)
    # Although using $lag=1 here, we prefer
    # lags=12 as BW proxies use the past 12-month values
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta1', 't_beta1', 'beta1_pvalue', 'beta2', 't_beta2', 'beta2_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], b[2], tstat[2], pval[2], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)

    y_reg = based[1:]*100
    x1 = based[:-1]*100
    x2 = PLSbased[:-1]
    X_reg = np.column_stack([x1, x2])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())



    print('----------------------------------------------------------------------------------')
    print('----                                  PCA                                     ----')
    print('----------------------------------------------------------------------------------')


    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(based[1:]*100, PCABW[:-1], 1, 1)
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta', 't_beta', 'beta_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)


    X_reg = sm.add_constant(PCABW[:-1], has_constant="add")
    model = sm.OLS(based[1:]*100, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())
    print(float(res.rsquared_adj)*100)



    y_reg = based[1:]*100
    x1 = based[:-1]*100
    x2 = PCABW[:-1]
    X_reg = np.column_stack([x1, x2])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())
    print(res.rsquared*100, res.rsquared_adj*100)

    y_reg = based[1:]*100
    x1 = based[:-1]*100
    # x2 = PLSbased[:-1]
    X_reg = np.column_stack([x1])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())

    plt.figure(figsize=(14, 6))
    # plt.plot(PLS_df, label = "our PLS result",  linewidth=2)
    plt.plot(PCA_df['PCA'], label = "PCABW(H data)", linewidth=2)
    plt.plot(logvol_df, label = "LogVol", linewidth=2)
    plt.title('PLS vs PCA Time Series')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    print(f'Correlation between LogRV and our PCA: {logvol_df['LogVol'].corr(PCA_df['PCA'])}')

    return logvol_df


def fit_illiquidity_pls(
    Macro1, Macro2, PCABW, PCA_df, cefd, date_index, logilliq, nipo, orthogonalize, pdnd, ripo, s,
):
    """Fit illiquidity pls."""
    # logilliq
    # target_R = np.asarray(logRx).reshape(-1)
    based = np.asarray(logilliq).reshape(-1)
    # T = target_R.shape[0]
    T = based.shape[0]

    BWvar1 = np.column_stack([cefd, s, nipo])
    BWvar1_o = orthogonal(BWvar1, Macro1, T)

    BWvar2 = np.column_stack([pdnd, ripo])
    BWvar2_o = orthogonal(BWvar2, Macro2, T)

    BWvar_o = np.column_stack([BWvar1_o, BWvar2_o])
    BWvar = np.column_stack([BWvar1, BWvar2])


    if orthogonalize == 1:
        PLSbased = pls2step(based,BWvar_o)
    else :
        PLSbased = pls2step(based,BWvar)


    PLSbased = -PLSbased

    logilliq_df = pd.DataFrame(PLSbased, index=date_index, columns=['Logilliq'])


    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(based[1:]*100, PLSbased[:-1], 1, 1)
    # Although using $lag=1 here, we prefer
    # lags=12 as BW proxies use the past 12-month values
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta', 't_beta', 'beta_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)


    y_reg = based[1:]*100
    x2 = PLSbased[:-1]
    X_reg = sm.add_constant(x2, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())


    y_reg = based[1:]*100
    x1 = based[:-1]*100
    x2 = PLSbased[:-1]
    X_reg = np.column_stack([x1, x2])

    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(y_reg, X_reg, 1, 1)
    # Although using $lag=1 here, we prefer
    # lags=12 as BW proxies use the past 12-month values
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta1', 't_beta1', 'beta1_pvalue', 'beta2', 't_beta2', 'beta2_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], b[2], tstat[2], pval[2], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)

    y_reg = based[1:]*100
    x1 = based[:-1]*100
    x2 = PLSbased[:-1]
    X_reg = np.column_stack([x1, x2])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())



    print('----------------------------------------------------------------------------------')
    print('----                                  PCA                                     ----')
    print('----------------------------------------------------------------------------------')


    b, tstat, pval, _, _, R2v, R2adj, _ = olsnw_sm(based[1:]*100, PCABW[:-1], 1, 1)
    rows = ['intercet', 't_intercept', 'intercept_pvalue', 'beta', 't_beta', 'beta_pvalue', 'R2(%)', 'adjR2(%)']
    values = [b[0], tstat[0], pval[0], b[1], tstat[1], pval[1], R2v*100, 100*R2adj]
    InSampleResult = pd.DataFrame({'rows': rows, 'values': values})

    print(InSampleResult)


    X_reg = sm.add_constant(PCABW[:-1], has_constant="add")
    model = sm.OLS(based[1:]*100, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())
    print(float(res.rsquared_adj)*100)



    y_reg = based[1:]*100
    x1 = based[:-1]*100
    x2 = PCABW[:-1]
    X_reg = np.column_stack([x1, x2])
    X_reg = sm.add_constant(X_reg, has_constant="add")
    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())
    print(res.rsquared*100, res.rsquared_adj*100)

    plt.figure(figsize=(14, 6))
    # plt.plot(PLS_df, label = "our PLS result",  linewidth=2)
    plt.plot(PCA_df['PCA'], label = "PCABW(H data)", linewidth=2)
    plt.plot(logilliq_df, label = "Logilliq", linewidth=2)
    plt.title('PLS vs PCA Time Series')
    plt.legend(); plt.grid(True); plt.tight_layout(); plt.show()

    print(f'Correlation between LogRV and our PCA: {logilliq_df['Logilliq'].corr(PCA_df['PCA'])}')

    return logilliq_df


def analyze_in_sample_factors(PCA_df, PLS_df, logRx, logilliq_df, logrv_df, logvol_df):
    """Analyze in sample factors."""
    sentiment = pd.DataFrame(index = PLS_df.index)
    sentiment = pd.concat([PCA_df, PLS_df, logrv_df, logvol_df, logilliq_df], axis = 1)

    # 計算相關係數矩陣
    corr_matrix = sentiment.corr()

    # 繪製熱力圖
    # plt.figure(figsize=(8, 6))
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title("Sentiment Correlation Heatmap")
    # plt.tight_layout()
    plt.show()

    based = logRx.reshape(-1)

    y_reg = based[1:]*100

    x1 = based[:-1]*100
    x2 = PLS_df[:-1]
    x3 = logrv_df[:-1]
    x4 = logvol_df[:-1]
    x5 = logilliq_df[:-1]
    X_reg = np.column_stack([x1, x2, x3, x4, x5])
    X_reg = sm.add_constant(X_reg, has_constant="add")

    model = sm.OLS(y_reg, X_reg)
    # cov_type='HAC' + maxlags => Newey-West
    res = model.fit(cov_type="HAC", cov_kwds={"maxlags": 1})
    print(res.summary())
    print(res.rsquared*100, res.rsquared_adj*100)

    return corr_matrix, sentiment


def setup_oos(OS_date, et_date, orthogonalize):
    """Setup oos."""
    if orthogonalize == 0:
        print('The results are based on PLS that is not orthogonalized by macro variables')
    else:
        print('The results are based on PLS that is orthogonalized by macro variables')

    print(f"OOS is from {OS_date} to {et_date}")


def build_expanding_factors(
    Macro1, Macro2, OS_date, PCA_df, cefd, logRx, logilliq, logrv, logvol, nipo, orthogonalize, output_dir, pdnd, ripo, s, tdate,
):
    """Build expanding factors."""
    # =========================================================
    # 1. 建立對齊後的 BW proxies
    # =========================================================

    # 當期 proxies：196507 ~ 202312
    BWvar1 = np.column_stack([
        cefd,       # CEFD_t
        s,          # equity share_t
        nipo        # NIPO_t
    ])

    # 落後 12 個月 proxies，對齊至 196507 ~ 202312
    BWvar2 = np.column_stack([
        pdnd,       # PDND_{t-12}
        ripo        # RIPO_{t-12}
    ])

    # =========================================================
    # 2. 確認所有資料的時間長度一致
    # =========================================================

    expected_T = len(tdate)

    objects_to_check = {
        "logRx": logRx,
        "logrv": logrv,
        "logvol": logvol,
        "logilliq": logilliq,
        "BWvar1": BWvar1,
        "BWvar2": BWvar2,
        "Macro1": Macro1,
        "Macro2": Macro2
    }

    for name, obj in objects_to_check.items():
        if len(obj) != expected_T:
            raise ValueError(
                f"{name} 的長度為 {len(obj)}，"
                f"但 tdate 的長度為 {expected_T}，時間沒有對齊。"
            )

    print(f"所有資料已對齊，樣本數 T = {expected_T}")
    print(f"資料期間：{int(tdate[0])} ~ {int(tdate[-1])}")


    # =========================================================
    # 3. 建立 expanding-window PLS sentiment 的函數
    # =========================================================

    def expanding_pls_sentiment(
        target,
        BWvar1,
        BWvar2,
        Macro1,
        Macro2,
        first_estimation_idx,
        orthogonalize=1,
        fill_initial_window=True,
        sign_flip=-1.0
    ):
        """
        建立 expanding-window PLS sentiment series。

        對日期 t：
        1. 使用 0 ~ t 的資料重新進行 macro orthogonalization。
        2. 使用 0 ~ t 的資料重新估計 PLS。
        3. 只保存當次估計中最新一期的 PLS sentiment，即 PLS_t。

        Parameters
        ----------
        target : array-like, shape (T,)
            PLS supervision target，例如 logRx、logrv、logvol、logilliq。

        first_estimation_idx : int
            第一個 expanding-window estimation endpoint。

        fill_initial_window : bool
            True：
                第一個 estimation window 內的歷史 PLS values
                會由首次估計結果補入，讓 series 從 196507 開始完整顯示。

            False：
                第一個 estimation date 以前全部保留 NaN，
                只有真正逐月 expanding 的部分有值。

        sign_flip : float
            設為 -1.0，對應你原本的：
                PLSbased = -PLSbased

        Returns
        -------
        expanding_series : ndarray, shape (T,)
            Expanding-window PLS sentiment series。
        """

        target = np.asarray(target).reshape(-1)

        BWvar1 = np.asarray(BWvar1)
        BWvar2 = np.asarray(BWvar2)
        Macro1 = np.asarray(Macro1)
        Macro2 = np.asarray(Macro2)

        T = len(target)

        if not (
            len(BWvar1) == T
            and len(BWvar2) == T
            and len(Macro1) == T
            and len(Macro2) == T
        ):
            raise ValueError("target、BW proxies 與 Macro variables 長度不一致。")

        expanding_series = np.full(T, np.nan)

        # t 代表本次 expanding window 的最後一個月份
        for t in range(first_estimation_idx, T):

            # 使用 0 ~ t，包含當月 t
            target_hist = target[:t + 1]

            bw1_hist = BWvar1[:t + 1, :]
            bw2_hist = BWvar2[:t + 1, :]

            mac1_hist = Macro1[:t + 1, :]
            mac2_hist = Macro2[:t + 1, :]

            T_hist = len(target_hist)

            # -----------------------------------------
            # Macro orthogonalization
            # 每個月都重新估計
            # -----------------------------------------
            if orthogonalize == 1:

                bw1_o_hist = orthogonal(
                    bw1_hist,
                    mac1_hist,
                    T_hist
                )

                bw2_o_hist = orthogonal(
                    bw2_hist,
                    mac2_hist,
                    T_hist
                )

                bw_hist = np.column_stack([
                    bw1_o_hist,
                    bw2_o_hist
                ])

            else:

                bw_hist = np.column_stack([
                    bw1_hist,
                    bw2_hist
                ])

            # -----------------------------------------
            # 重新估計 PLS sentiment
            # -----------------------------------------
            pls_hist = pls2step(
                target_hist,
                bw_hist
            )

            pls_hist = np.asarray(pls_hist).reshape(-1)

            # 保持和原本 PLS sentiment 相同的方向
            pls_hist = sign_flip * pls_hist

            # -----------------------------------------
            # 保存 expanding-window sentiment
            # -----------------------------------------
            if t == first_estimation_idx and fill_initial_window:

                # 第一個 estimation window 的整段 PLS
                # 用來補上 196507 至第一個 estimation date
                expanding_series[:t + 1] = pls_hist

            else:

                # 之後每一次只保存新月份的 PLS_t
                expanding_series[t] = pls_hist[-1]

        return expanding_series


    # =========================================================
    # 4. 設定第一個 estimation window
    # =========================================================

    # 對應你原本 OOS 設定：
    # 196507 ~ 198506 是 initial estimation sample，
    # 198507 開始逐月更新 expanding window。
    FIRST_ESTIMATION_DATE = OS_date

    first_idx_array = np.where(tdate == FIRST_ESTIMATION_DATE)[0]

    if len(first_idx_array) == 0:
        raise ValueError(
            f"FIRST_ESTIMATION_DATE={FIRST_ESTIMATION_DATE} "
            "不存在於 tdate 中。"
        )

    first_estimation_idx = int(first_idx_array[0])

    print(
        f"第一個 expanding estimation endpoint："
        f"{int(tdate[first_estimation_idx])}"
    )

    print(
        f"初始 estimation window："
        f"{int(tdate[0])} ~ {int(tdate[first_estimation_idx])}"
    )


    # =========================================================
    # 5. 建構四條 expanding-window PLS sentiment series
    # =========================================================

    PLS_logrx_expanding = expanding_pls_sentiment(
        target=logRx,
        BWvar1=BWvar1,
        BWvar2=BWvar2,
        Macro1=Macro1,
        Macro2=Macro2,
        first_estimation_idx=first_estimation_idx,
        orthogonalize=orthogonalize,
        fill_initial_window=True,
        sign_flip=-1.0
    )

    PLS_logrv_expanding = expanding_pls_sentiment(
        target=logrv,
        BWvar1=BWvar1,
        BWvar2=BWvar2,
        Macro1=Macro1,
        Macro2=Macro2,
        first_estimation_idx=first_estimation_idx,
        orthogonalize=orthogonalize,
        fill_initial_window=True,
        sign_flip=-1.0
    )

    PLS_logvol_expanding = expanding_pls_sentiment(
        target=logvol,
        BWvar1=BWvar1,
        BWvar2=BWvar2,
        Macro1=Macro1,
        Macro2=Macro2,
        first_estimation_idx=first_estimation_idx,
        orthogonalize=orthogonalize,
        fill_initial_window=True,
        sign_flip=-1.0
    )

    PLS_logilliq_expanding = expanding_pls_sentiment(
        target=logilliq,
        BWvar1=BWvar1,
        BWvar2=BWvar2,
        Macro1=Macro1,
        Macro2=Macro2,
        first_estimation_idx=first_estimation_idx,
        orthogonalize=orthogonalize,
        fill_initial_window=True,
        sign_flip=-1.0
    )


    # =========================================================
    # 6. 建立正確的月日期索引
    # =========================================================

    date_index = pd.to_datetime(
        pd.Series(tdate)
          .astype(int)
          .astype(str),
        format="%Y%m"
    )

    date_index = pd.DatetimeIndex(
        date_index,
        name="Date"
    )


    # =========================================================
    # 7. 建立標準格式 DataFrame
    #    每一列是一個月份，每一欄是一條 sentiment series
    # =========================================================

    PLS_sentiment_df = pd.DataFrame(
        {
            "logrx-aligned": PLS_logrx_expanding,
            "logrv-aligned": PLS_logrv_expanding,
            "logvol-aligned": PLS_logvol_expanding,
            "logilliq-aligned": PLS_logilliq_expanding
        },
        index=date_index
    )

    print("\nPLS sentiment DataFrame：")
    print(PLS_sentiment_df)

    print("\nDataFrame shape：")
    print(PLS_sentiment_df.shape)

    print("\n資料期間：")
    print(
        PLS_sentiment_df.index.min(),
        "~",
        PLS_sentiment_df.index.max()
    )



    # 假設使用已對齊時間長度的 s (Baker-Wurgler sentiment) 作為基準
    # 如果你要用其他變數作為 benchmark，請替換 benchmark_series 變數
    benchmark_series = PCA_df['PCA']

    # 複製一份準備做方向校正的 DataFrame
    PLS_sentiment_corrected = PLS_sentiment_df.copy()

    print("=== PLS 因子方向校正檢查 ===")
    for col in PLS_sentiment_corrected.columns:
        # 提取該因子的數值 (1D array)
        factor_series = PLS_sentiment_corrected[col].to_numpy()

        # 計算 Pearson 相關係數
        corr = np.corrcoef(factor_series, benchmark_series)[0, 1]

        # 方向判定與翻轉
        if corr < 0:
            PLS_sentiment_corrected[col] = -factor_series
            print(f"{col:18} | 原始相關係數: {corr:>7.4f}  ->  已翻轉 (-1)")
        else:
            print(f"{col:18} | 原始相關係數: {corr:>7.4f}  ->  保持原方向")

    # 再次計算校正後的相關係數，確保一切都是正數
    print("\n=== 校正後的相關係數 (Check) ===")
    for col in PLS_sentiment_corrected.columns:
        new_corr = np.corrcoef(PLS_sentiment_corrected[col], benchmark_series)[0, 1]
        print(f"{col:18} | 新相關係數: {new_corr:>7.4f}")

    # 最後，把修正後的 DataFrame 覆蓋原本的變數，或是直接使用 PLS_sentiment_corrected
    # 去匯出 Excel 與畫圖：
    PLS_sentiment_df = PLS_sentiment_corrected


    # =========================================================
    # 9. 匯出 Excel
    # =========================================================

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "PLS_expanding_sentiment_196507_202312_1.xlsx"

    with pd.ExcelWriter(
        output_path,
        engine="openpyxl",
        datetime_format="yyyy-mm"
    ) as writer:

        # 標準時間序列格式：
        # 日期放直的，四個 sentiment 放橫的
        PLS_sentiment_df.to_excel(
            writer,
            sheet_name="Date_indexed_series",
            index=True
        )



    print("\nExcel 已匯出：")
    print(output_path)


    # 使用你剛剛建立好的 PLS_sentiment_df 直接繪製子圖
    axes = PLS_sentiment_df.plot(
        subplots=True,           # 畫成 4 張獨立的子圖，避免數值尺度互相干擾
        figsize=(12, 10),        # 設定畫布大小
        title=[
            "PLS Sentiment (Target: logRx)",
            "PLS Sentiment (Target: logrv)",
            "PLS Sentiment (Target: logvol)",
            "PLS Sentiment (Target: logilliq)"
        ],
        grid=True,
        linewidth=1.2,
        color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'] # 給予不同顏色區分
    )

    # 設定分界線日期：1985年7月
    boundary_date = pd.to_datetime(str(OS_date), format="%Y%m")

    # 針對每一張子圖做細部微調
    for ax in axes:
        # 畫出 1985-07 的分界線
        ax.axvline(
            x=boundary_date,
            color='red',
            linestyle='--',
            linewidth=1.5,
            label=f"{boundary_date:%Y-%m} Expanding Starts"
        )

        # 顯示圖例
        ax.legend(loc='best')
        # Y軸標籤
        ax.set_ylabel("Sentiment")

    plt.xlabel("Date")
    plt.tight_layout() # 自動調整間距避免重疊
    plt.show()

    return BWvar1, BWvar2, PLS_sentiment_df, output_path


def expanding_mean_forecasts(target, proxy1, proxy2, macro1, macro2, start, *,
                             orthogonalize, pca=False, factor_targets=None):
    """Fit each forecast using observations strictly before its target month."""
    target = np.asarray(target).reshape(-1)
    factor_targets = (target,) if factor_targets is None else factor_targets
    forecasts = np.full(len(target), np.nan)
    benchmark = np.full(len(target), np.nan)
    for t in range(start, len(target)):
        first, second = proxy1[:t], proxy2[:t]
        if orthogonalize:
            first = orthogonal(first, macro1[:t], t)
            second = orthogonal(second, macro2[:t], t)
        proxies = np.column_stack((first, second))
        if pca:
            factors = [np.asarray(pca2stage(proxies)).reshape(-1)]
        else:
            factors = [
                np.asarray(pls2step(series[:t], proxies)).reshape(-1)
                for series in factor_targets
            ]
        design = np.column_stack([np.ones(t), *factors])
        coefficients = lstsq(design[:-1], target[1:t], rcond=None)[0]
        forecasts[t] = design[-1] @ coefficients
        benchmark[t] = target[:t].mean()
    return forecasts, benchmark


def evaluate_mean_forecasts(label, target, forecasts, benchmark, start):
    """Compare the model with the expanding historical mean."""
    r2, cumulative_error = R2oostest(
        target[start:], benchmark[start:], forecasts[start:], nwlags=12,
    )
    print(f"{label} OOS result")
    print(pd.DataFrame({
        "rows": ["R2os(%)", "p-value", "t-value"],
        "values": [r2[0], r2[1], r2[4]],
    }))
    return cumulative_error, r2


def forecast_return_pls(BWvar1, BWvar2, Macro1, Macro2, OS_date,
                        orthogonalize, target_R, tdate):
    """Forecast the log excess return using the return-aligned factor."""
    matches = np.flatnonzero(tdate == OS_date)
    if not matches.size:
        raise ValueError(f"OS_date {OS_date} is not in tdate")
    start = int(matches[0])
    forecasts, benchmark = expanding_mean_forecasts(
        target_R, BWvar1, BWvar2, Macro1, Macro2, start,
        orthogonalize=orthogonalize,
    )
    csfe, r2 = evaluate_mean_forecasts("PLS", target_R, forecasts, benchmark, start)
    return csfe, r2, forecasts[start:], start


def forecast_return_pca(BWall1, BWall2, Macro1, Macro2, orthogonalize, t_os, target_R):
    """Forecast the log excess return using the PCA factor."""
    forecasts, benchmark = expanding_mean_forecasts(
        target_R, BWall1, BWall2, Macro1, Macro2, t_os,
        orthogonalize=orthogonalize, pca=True,
    )
    csfe, r2 = evaluate_mean_forecasts("PCA", target_R, forecasts, benchmark, t_os)
    return csfe, r2, forecasts[t_os:], target_R[t_os:]


def plot_return_forecasts(Ros_SENT_OS, Ros_SENT_PCA_OS, rvw_OS, t_os, tdate):
    """Plot return forecasts."""
    tos = tdate[t_os:]  # 例如 yyyymm 整數
    yr  = tos // 100
    mm  = tos - yr * 100
    dates = pd.to_datetime(dict(year=yr, month=mm, day=1))

    plt.figure(figsize=(8,6))
    plt.plot(dates, Ros_SENT_PCA_OS, linewidth=1)
    plt.plot(dates, Ros_SENT_OS, linewidth=1)
    plt.plot(dates, rvw_OS, linewidth=0.5)
    # plt.plot(df_xls['Date'], df_xls['Ros_SENT_PLS'], label='Ros_SENT_PLS (Excel)', linewidth=1, linestyle='--')
    plt.axhline(0, color='black', linewidth=0.5)
    plt.title('Ros_SENT_OS')
    plt.xlabel('Date')
    plt.ylabel('Ros_SENT_OS')
    plt.xlim(pd.Timestamp(year=dates.iloc[0].year, month=1, day=1), dates.iloc[-1] + pd.offsets.MonthEnd())
    plt.grid(True, alpha=0.3);plt.tight_layout();plt.show()


def forecast_rv_pls(BWvar1, BWvar2, Macro1, Macro2, logrv, orthogonalize, t_os):
    """Forecast LogRV using its aligned PLS factor."""
    target = np.asarray(logrv).reshape(-1)
    forecasts, benchmark = expanding_mean_forecasts(
        target, BWvar1, BWvar2, Macro1, Macro2, t_os, orthogonalize=orthogonalize,
    )
    return evaluate_mean_forecasts("LogRV", target, forecasts, benchmark, t_os)


def forecast_volume_pls(BWvar1, BWvar2, Macro1, Macro2, logvol, orthogonalize, t_os):
    """Forecast LogVol using its aligned PLS factor."""
    target = np.asarray(logvol).reshape(-1)
    forecasts, benchmark = expanding_mean_forecasts(
        target, BWvar1, BWvar2, Macro1, Macro2, t_os, orthogonalize=orthogonalize,
    )
    return evaluate_mean_forecasts("LogVol", target, forecasts, benchmark, t_os)


def forecast_illiquidity_pls(BWvar1, BWvar2, Macro1, Macro2, logilliq, orthogonalize, t_os):
    """Forecast Logilliq using its aligned PLS factor."""
    target = np.asarray(logilliq).reshape(-1)
    forecasts, benchmark = expanding_mean_forecasts(
        target, BWvar1, BWvar2, Macro1, Macro2, t_os, orthogonalize=orthogonalize,
    )
    return evaluate_mean_forecasts("Logilliq", target, forecasts, benchmark, t_os)


def forecast_return_with_four_factors(
    BWvar1, BWvar2, Macro1, Macro2, logilliq, logrv, logvol,
    orthogonalize, t_os, target_R,
):
    """Forecast returns using factors aligned to all four targets."""
    forecasts, benchmark = expanding_mean_forecasts(
        target_R, BWvar1, BWvar2, Macro1, Macro2, t_os,
        orthogonalize=orthogonalize,
        factor_targets=tuple(np.asarray(series).reshape(-1)
                             for series in (target_R, logrv, logvol, logilliq)),
    )
    return evaluate_mean_forecasts("Four-factor PLS", target_R, forecasts, benchmark, t_os)


def portfolio_variance(Rx, orthogonalize):
    """Portfolio variance."""
    if orthogonalize == 0:
        print('The results are based on PLS that is not orthogonalized by macro variables')
    else:
        print('The results are based on PLS that is orthogonalized by macro variables')

    # Svar -> IS/OOS use logRx; investing uses Rx
    Rx_series = pd.Series(Rx)
    Svar_series = Rx_series.rolling(window=60).var(ddof=0)   # 60期變異數

    # 轉回 numpy array
    Svar = Svar_series.to_numpy()

    return Svar


def portfolio_utility_gain(excess_returns, risk_free, variance, forecasts, benchmark,
                           start, transaction_cost=0.0):
    """Compute the annualized CER gain in percentage points."""
    gamma = 5
    realized = excess_returns[start:]
    risk_free = risk_free[start:]
    lagged_variance = variance[start - 1:-1]

    def certainty_equivalent(prediction):
        weights = np.clip(prediction[start:] / (gamma * lagged_variance), 0, 1.5)
        returns = risk_free + weights * realized
        if transaction_cost:
            returns -= transaction_cost * np.abs(np.diff(weights, prepend=0.0))
        return returns.mean() - 0.5 * gamma * returns.var()

    gain = 1200 * (certainty_equivalent(forecasts) - certainty_equivalent(benchmark))
    print(f"Utility gain with {transaction_cost * 10000:g} bps transaction cost: {gain:.4f}")
    return gain


def backtest_portfolio(Rx, Rf, Svar, proxy1, proxy2, macro1, macro2, start, *,
                       orthogonalize, pca=False):
    """Report the gain before costs and with 50 bps trading costs."""
    if start < 60:
        raise ValueError("Portfolio evaluation requires at least 60 training months.")
    forecasts, benchmark = expanding_mean_forecasts(
        Rx, proxy1, proxy2, macro1, macro2, start,
        orthogonalize=orthogonalize, pca=pca,
    )
    return {
        "dCER": portfolio_utility_gain(Rx, Rf, Svar, forecasts, benchmark, start),
        "dCER_50bps": portfolio_utility_gain(
            Rx, Rf, Svar, forecasts, benchmark, start, transaction_cost=0.005,
        ),
    }


def main(data_dir="data", output_dir="output", *, OS_date=198507, orthogonalize=True):
    """Run the analysis and return results grouped by step."""
    data_dir = Path(data_dir)
    st_date, et_date = 196507, 202312
    output_dir = Path(output_dir)
    results = {}

    Rf, Rx, logRx, logilliq, logrv, logvol, tdate = load_market_data(data_dir, et_date, st_date)
    (
        BWvarAll, Macro, Macro1, Macro2, cefd, nipo, pdnd, ripo, s,
    ) = load_sentiment_proxies(data_dir, et_date)
    PLS, target_R = fit_return_pls(Macro1, Macro2, cefd, logRx, nipo, orthogonalize, pdnd, ripo, s)
    results["fit_return_pls"] = {
        "PLS": PLS,
    }
    PLS_df, corr, date_index, et, st = compare_huang_index(PLS, data_dir, et_date, st_date)
    results["compare_huang_index"] = {
        "PLS_df": PLS_df,
        "corr": corr,
    }
    (
        BWall1, BWall2, InSampleResult, Macro1, Macro2, PCABW, PCA_df,
    ) = fit_pca(BWvarAll, Macro, date_index, orthogonalize, target_R)
    results["fit_pca"] = {
        "PCA_df": PCA_df,
        "InSampleResult": InSampleResult,
    }
    compare_baker_wurgler_index(PCA_df, PLS_df, data_dir, et, st)
    logrv_df, target_R = fit_rv_pls(
        Macro1, Macro2, PCABW, PCA_df, cefd, date_index, logRx, logrv, nipo, orthogonalize, pdnd, ripo, s,
    )
    results["fit_rv_pls"] = {
        "logrv_df": logrv_df,
    }
    logvol_df = fit_volume_pls(
        Macro1, Macro2, PCABW, PCA_df, cefd, date_index, logvol, nipo, orthogonalize, pdnd, ripo, s,
    )
    results["fit_volume_pls"] = {
        "logvol_df": logvol_df,
    }
    logilliq_df = fit_illiquidity_pls(
        Macro1, Macro2, PCABW, PCA_df, cefd, date_index, logilliq, nipo, orthogonalize, pdnd, ripo, s,
    )
    results["fit_illiquidity_pls"] = {
        "logilliq_df": logilliq_df,
    }
    corr_matrix, sentiment = analyze_in_sample_factors(PCA_df, PLS_df, logRx, logilliq_df, logrv_df, logvol_df)
    results["analyze_in_sample_factors"] = {
        "sentiment": sentiment,
        "corr_matrix": corr_matrix,
    }
    setup_oos(OS_date, et_date, orthogonalize)
    BWvar1, BWvar2, PLS_sentiment_df, output_path = build_expanding_factors(
        Macro1, Macro2, OS_date, PCA_df, cefd, logRx, logilliq, logrv, logvol, nipo, orthogonalize, output_dir, pdnd, ripo, s, tdate,
    )
    results["build_expanding_factors"] = {
        "PLS_sentiment_df": PLS_sentiment_df,
        "output_path": output_path,
    }
    CSFE, R2oos, Ros_SENT_OS, t_os = forecast_return_pls(
        BWvar1, BWvar2, Macro1, Macro2, OS_date, orthogonalize, target_R, tdate,
    )
    results["forecast_return_pls"] = {
        "R2oos": R2oos,
        "CSFE": CSFE,
    }
    CSFE, R2oos, Ros_SENT_PCA_OS, rvw_OS = forecast_return_pca(BWall1, BWall2, Macro1, Macro2, orthogonalize, t_os, target_R)
    results["forecast_return_pca"] = {
        "R2oos": R2oos,
        "CSFE": CSFE,
    }
    plot_return_forecasts(Ros_SENT_OS, Ros_SENT_PCA_OS, rvw_OS, t_os, tdate)
    CSFE, R2oos = forecast_rv_pls(BWvar1, BWvar2, Macro1, Macro2, logrv, orthogonalize, t_os)
    results["forecast_rv_pls"] = {
        "R2oos": R2oos,
        "CSFE": CSFE,
    }
    CSFE, R2oos = forecast_volume_pls(BWvar1, BWvar2, Macro1, Macro2, logvol, orthogonalize, t_os)
    results["forecast_volume_pls"] = {
        "R2oos": R2oos,
        "CSFE": CSFE,
    }
    CSFE, R2oos = forecast_illiquidity_pls(
        BWvar1, BWvar2, Macro1, Macro2, logilliq, orthogonalize, t_os,
    )
    results["forecast_illiquidity_pls"] = {
        "R2oos": R2oos,
        "CSFE": CSFE,
    }
    CSFE, R2oos = forecast_return_with_four_factors(
        BWvar1, BWvar2, Macro1, Macro2, logilliq, logrv, logvol, orthogonalize, t_os, target_R,
    )
    results["forecast_return_with_four_factors"] = {
        "R2oos": R2oos,
        "CSFE": CSFE,
    }
    Svar = portfolio_variance(Rx, orthogonalize)
    results["backtest_pls_portfolio"] = backtest_portfolio(
        Rx, Rf, Svar, BWvar1, BWvar2, Macro1, Macro2, t_os,
        orthogonalize=orthogonalize,
    )
    results["backtest_pca_portfolio"] = backtest_portfolio(
        Rx, Rf, Svar, BWall1, BWall2, Macro1, Macro2, t_os,
        orthogonalize=orthogonalize, pca=True,
    )

    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data", help="Folder containing the Excel files")
    parser.add_argument("--oos-date", type=int, default=198507, help="First OOS month (YYYYMM)")
    parser.add_argument("--raw-proxies", action="store_true", help="Use raw sentiment proxies")
    parser.add_argument("--output-dir", default="output", help="Folder for generated Excel files")
    args = parser.parse_args()
    main(
        data_dir=args.data_dir, output_dir=args.output_dir, OS_date=args.oos_date,
        orthogonalize=not args.raw_proxies,
    )
