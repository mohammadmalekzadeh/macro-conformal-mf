from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def categorize_fred_variables(columns: List[str]) -> pd.Series:
    """دسته‌بندی تقریبی متغیرهای FRED-MD/QD بر اساس پیشوند/نام رایج برای گزارش اقتصادی."""
    cats = {}
    for c in columns:
        cu = c.upper()
        if cu in {"GDPC1", "PCECC96", "GPDIC1", "FPIX", "PNFIX", "PRFIX", "EXPGSC1", "IMPGSC1", "GCEC1", "DPIC96"}:
            cats[c] = "Output & Expenditure"
        elif any(k in cu for k in ["CPI", "PCE", "PPI", "WPS", "GDPCTPI", "GPDICTPI", "DEF", "OILPRICE", "PPICMM", "RG3Q", "RG3M"]):
            cats[c] = "Prices & Inflation"
        elif any(k in cu for k in ["UNRATE", "PAYEMS", "EMP", "UEMP", "CLAIMS", "HWI", "AWH", "CES", "HOABS", "HOAMS", "HOANBS", "CIVPART", "LNS"]):
            cats[c] = "Labor Market"
        elif any(k in cu for k in ["FEDFUNDS", "TB3", "TB6", "GS1", "GS5", "GS10", "AAA", "BAA", "MORTGAGE", "FFM", "TB3SM", "CP3M", "COMPAP"]):
            cats[c] = "Interest Rates & Spreads"
        elif any(k in cu for k in ["M1", "M2", "BOGMBASE", "TOTRES", "NONBORRES", "BUSLOANS", "REALLN", "NONREVSL", "REVOLSL", "TOTALSL", "CONSPI", "INVEST", "BUSINV", "ISRATIO"]):
            cats[c] = "Money & Credit"
        elif any(k in cu for k in ["S&P", "VIX", "NASDAQ", "NIKKEI", "EXUSEU", "EXSZUS", "EXJPUS", "EXUSUK", "EXCAUS", "TWEX"]):
            cats[c] = "Financial & FX"
        elif any(k in cu for k in ["HOUST", "PERMIT", "UMCSENT", "USEPU", "INDPRO", "IP", "CUMFNS", "TCU", "CMRMTSPL", "RETAIL", "RSAFS", "AMDM", "ACOGNO"]):
            cats[c] = "Activity, Housing & Surveys"
        else:
            cats[c] = "Balance Sheet & Other"
    return pd.Series(cats, name="category")


def top_target_correlations(
    df_trans: pd.DataFrame, targets: List[str], top_k: int = 15, method: str = "pearson"
) -> pd.DataFrame:
    """محاسبه قوی‌ترین همبستگی‌های مثبت و منفی هر متغیر هدف با سایر متغیرها."""
    records = []
    for t in targets:
        if t not in df_trans.columns:
            continue
        corr = df_trans.corr(method=method)[t].drop(labels=[t], errors="ignore").dropna()
        top_pos = corr.sort_values(ascending=False).head(top_k)
        top_neg = corr.sort_values(ascending=True).head(top_k)
        for v, val in top_pos.items():
            records.append({"target": t, "direction": "positive", "variable": v, "corr": val})
        for v, val in top_neg.items():
            records.append({"target": t, "direction": "negative", "variable": v, "corr": val})
    return pd.DataFrame(records)


def pca_factor_diagnostics(df_trans: pd.DataFrame, n_components: int = 10) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """تحلیل مؤلفه‌های اصلی روی زیرمجموعه متغیرهای کم‌نقص برای سنجش هم‌خطی و ساختار عاملی."""
    valid_cols = df_trans.columns[df_trans.isna().mean() < 0.05]
    sub = df_trans[valid_cols].dropna()
    scaler = StandardScaler()
    X = scaler.fit_transform(sub)

    k = min(n_components, X.shape[1], X.shape[0] - 1)
    pca = PCA(n_components=k, random_state=42)
    scores = pca.fit_transform(X)

    evr = pd.DataFrame(
        {
            "component": [f"PC{i+1}" for i in range(k)],
            "explained_variance_ratio": pca.explained_variance_ratio_,
            "cumulative_variance_ratio": np.cumsum(pca.explained_variance_ratio_),
        }
    )

    loadings = pd.DataFrame(
        pca.components_.T,
        index=valid_cols,
        columns=[f"PC{i+1}" for i in range(k)],
    )
    return evr, loadings


def md_to_qd_alignment_corr(
    md_trans: pd.DataFrame,
    qd_trans: pd.DataFrame,
    md_vars: List[str],
    qd_targets: List[str],
    agg_method: str = "mean",
) -> pd.DataFrame:
    """تجمیع تقویمی MD به فصل و سنجش همبستگی با اهداف QD بدون تداخل نام ستون‌ها."""
    avail_md = [v for v in md_vars if v in md_trans.columns]
    avail_qd = [v for v in qd_targets if v in qd_trans.columns]
    if not avail_md or not avail_qd:
        return pd.DataFrame()

    md_sub = md_trans[avail_md].copy()
    if agg_method == "last":
        md_q = md_sub.resample("QE").last()
    else:
        md_q = md_sub.resample("QE").mean()

    md_q_period = md_q.copy()
    md_q_period.index = md_q_period.index.to_period("Q")
    md_q_period = md_q_period.add_prefix("MD_")

    qd_q_period = qd_trans[avail_qd].copy()
    qd_q_period.index = qd_q_period.index.to_period("Q")
    qd_q_period = qd_q_period.add_prefix("QD_")

    merged = md_q_period.join(qd_q_period, how="inner")
    if merged.empty:
        return pd.DataFrame()

    md_cols = [f"MD_{v}" for v in avail_md]
    qd_cols = [f"QD_{v}" for v in avail_qd]
    corr_mat = merged.corr().loc[md_cols, qd_cols]
    corr_mat.index = avail_md
    corr_mat.columns = avail_qd
    return corr_mat


def rolling_regime_stability(
    df_trans: pd.DataFrame, targets: List[str], window: int = 40
) -> pd.DataFrame:
    """سنجش تغییر واریانس غلتشی و همبستگی با INDPRO/UNRATE در دوره‌های مختلف برای تشخیص ناپایداری."""
    anchor = "UNRATE" if "UNRATE" in df_trans.columns else df_trans.columns[0]
    rows = []
    for t in targets:
        if t not in df_trans.columns:
            continue
        r_std = df_trans[t].rolling(window).std().dropna()
        r_corr = df_trans[t].rolling(window).corr(df_trans[anchor]).dropna() if anchor in df_trans.columns else pd.Series(dtype=float)

        pre_covid_std = r_std.loc[: "2019-12-31"].mean() if len(r_std.loc[: "2019-12-31"]) > 0 else np.nan
        covid_peak_std = r_std.loc["2020-01-01":"2022-12-31"].max() if len(r_std.loc["2020-01-01":"2022-12-31"]) > 0 else np.nan
        post_std = r_std.loc["2023-01-01":].mean() if len(r_std.loc["2023-01-01":]) > 0 else np.nan

        corr_min = r_corr.min() if len(r_corr) > 0 else np.nan
        corr_max = r_corr.max() if len(r_corr) > 0 else np.nan

        rows.append(
            {
                "target": t,
                "pre_2020_roll_std": pre_covid_std,
                "covid_20_22_peak_std": covid_peak_std,
                "post_2022_roll_std": post_std,
                "vol_jump_ratio": (covid_peak_std / pre_covid_std) if (pre_covid_std and pre_covid_std > 0) else np.nan,
                f"roll_corr_with_{anchor}_min": corr_min,
                f"roll_corr_with_{anchor}_max": corr_max,
                f"roll_corr_swing": (corr_max - corr_min) if (pd.notna(corr_min) and pd.notna(corr_max)) else np.nan,
            }
        )
    return pd.DataFrame(rows)
