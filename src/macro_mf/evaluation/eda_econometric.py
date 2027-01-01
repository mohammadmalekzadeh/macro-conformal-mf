from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller, kpss, grangercausalitytests
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


def econometric_diagnostics_table(
    df_trans: pd.DataFrame, variables: List[str], max_lag: int = 4
) -> pd.DataFrame:
    """
    مجموعه آزمون‌های توصیفی و استنباطی اقتصادسنجی برای متغیرهای کلیدی:
    - گشتاورها (میانگین، انحراف معیار، چولگی، کشیدگی اضافی)
    - آزمون نرمالیتی Jarque-Bera
    - آزمون ایستایی ADF و KPSS
    - آزمون خودهمبستگی Ljung-Box
    - آزمون اثر ARCH (ناهمسانی واریانس شرطی) برای توجیه کانفورمال تطبیقی
    """
    rows = []
    for v in variables:
        if v not in df_trans.columns:
            continue
        s = df_trans[v].dropna()
        if len(s) < 40:
            continue

        mean = float(s.mean())
        std = float(s.std(ddof=1))
        skew = float(stats.skew(s))
        kurt = float(stats.kurtosis(s))  # excess kurtosis

        # 1. Jarque-Bera Normality
        jb_stat, jb_p = stats.jarque_bera(s)

        # 2. ADF (H0: unit root / non-stationary)
        try:
            adf_stat, adf_p = adfuller(s, maxlag=min(12, len(s) // 4), autolag="AIC")[:2]
        except Exception:
            adf_stat, adf_p = np.nan, np.nan

        # 3. KPSS (H0: level stationary)
        try:
            kpss_stat, kpss_p = kpss(s, regression="c", nlags="auto")[:2]
        except Exception:
            kpss_stat, kpss_p = np.nan, np.nan

        # 4. Ljung-Box (H0: no autocorrelation up to lag max_lag)
        try:
            lb = acorr_ljungbox(s, lags=[max_lag], return_df=True)
            lb_stat = float(lb["lb_stat"].iloc[0])
            lb_p = float(lb["lb_pvalue"].iloc[0])
        except Exception:
            lb_stat, lb_p = np.nan, np.nan

        # 5. ARCH LM test (H0: no conditional heteroskedasticity)
        try:
            arch_stat, arch_p, _, _ = het_arch(s, nlags=max_lag)
        except Exception:
            arch_stat, arch_p = np.nan, np.nan

        rows.append(
            {
                "variable": v,
                "n_obs": len(s),
                "mean": mean,
                "std": std,
                "skewness": skew,
                "excess_kurtosis": kurt,
                "jb_stat": float(jb_stat),
                "jb_p": float(jb_p),
                "is_normal_5pct": bool(jb_p >= 0.05),
                "adf_p": float(adf_p) if pd.notna(adf_p) else np.nan,
                "kpss_p": float(kpss_p) if pd.notna(kpss_p) else np.nan,
                "lb_stat": lb_stat,
                "lb_p": lb_p,
                "has_autocorr_5pct": bool(lb_p < 0.05) if pd.notna(lb_p) else False,
                "arch_stat": float(arch_stat) if pd.notna(arch_stat) else np.nan,
                "arch_p": float(arch_p) if pd.notna(arch_p) else np.nan,
                "has_arch_5pct": bool(arch_p < 0.05) if pd.notna(arch_p) else False,
            }
        )
    return pd.DataFrame(rows)


def regime_comparison_tests(
    df_trans: pd.DataFrame,
    variables: List[str],
    break_date: str = "2020-01-01",
) -> pd.DataFrame:
    """
    آزمون استنباطی تفاوت میانگین (Welch's t-test) و تفاوت واریانس (Levene's test)
    قبل و بعد از یک نقطه شکست ساختاری کلیدی (مثلاً پاندمی 2020).
    """
    rows = []
    cut = pd.Timestamp(break_date)
    for v in variables:
        if v not in df_trans.columns:
            continue
        s = df_trans[v].dropna()
        pre = s.loc[s.index < cut]
        post = s.loc[s.index >= cut]
        if len(pre) < 10 or len(post) < 10:
            continue

        t_stat, t_p = stats.ttest_ind(pre, post, equal_var=False)
        lev_stat, lev_p = stats.levene(pre, post, center="median")

        rows.append(
            {
                "variable": v,
                "break_date": break_date,
                "n_pre": len(pre),
                "n_post": len(post),
                "mean_pre": float(pre.mean()),
                "mean_post": float(post.mean()),
                "std_pre": float(pre.std(ddof=1)),
                "std_post": float(post.std(ddof=1)),
                "vol_ratio_post_to_pre": float(post.std(ddof=1) / pre.std(ddof=1)) if pre.std(ddof=1) > 0 else np.nan,
                "welch_t_p": float(t_p),
                "mean_shift_5pct": bool(t_p < 0.05),
                "levene_p": float(lev_p),
                "var_shift_5pct": bool(lev_p < 0.05),
            }
        )
    return pd.DataFrame(rows)


def granger_causality_to_target(
    md_quarterly: pd.DataFrame,
    qd_target: pd.Series,
    predictors: List[str],
    max_lag: int = 4,
) -> pd.DataFrame:
    """
    آزمون علیت گرنجر (Granger Causality) از پیش‌بین‌های ماهیانه تجمیع‌شده به فصلی به سمت متغیر هدف فصلی.
    """
    rows = []
    target_name = qd_target.name or "target"
    for p in predictors:
        if p not in md_quarterly.columns:
            continue
        pair = pd.concat([qd_target, md_quarterly[p]], axis=1).dropna()
        pair.columns = [target_name, p]
        if len(pair) < max_lag * 10:
            continue
        try:
            res = grangercausalitytests(pair[[target_name, p]], maxlag=max_lag, verbose=False)
            pvals = {lag: res[lag][0]["ssr_ftest"][1] for lag in range(1, max_lag + 1)}
            best_lag = min(pvals, key=pvals.get)
            rows.append(
                {
                    "target": target_name,
                    "predictor_md_q": p,
                    "best_lag": best_lag,
                    "min_p_value": float(pvals[best_lag]),
                    "p_lag1": float(pvals.get(1, np.nan)),
                    "p_lag2": float(pvals.get(2, np.nan)),
                    "p_lag4": float(pvals.get(4, np.nan)),
                    "granger_causes_5pct": bool(pvals[best_lag] < 0.05),
                }
            )
        except Exception:
            continue
    return pd.DataFrame(rows).sort_values("min_p_value")


def build_aligned_md_quarterly(
    md_trans: pd.DataFrame, qd_trans: pd.DataFrame, md_vars: List[str], agg: str = "mean"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    هم‌ترازی تمیز MD -> فصل بر اساس Period('Q') تا تداخل تاریخی نداشته باشیم.
    """
    avail = [v for v in md_vars if v in md_trans.columns]
    md_sub = md_trans[avail].copy()
    if agg == "last":
        md_q = md_sub.resample("QE").last()
    else:
        md_q = md_sub.resample("QE").mean()
    md_q.index = md_q.index.to_period("Q")

    qd_q = qd_trans.copy()
    qd_q.index = qd_q.index.to_period("Q")

    common = md_q.index.intersection(qd_q.index)
    return md_q.loc[common], qd_q.loc[common]
