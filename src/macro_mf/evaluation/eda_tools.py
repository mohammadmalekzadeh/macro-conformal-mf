from typing import Dict, Tuple, Optional
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import adfuller


def check_vintage_schema(
    vintages: Dict[str, Tuple[pd.DataFrame, pd.Series, Optional[pd.Series]]]
) -> pd.DataFrame:
    """مقایسه تعداد سطر، ستون، بازه زمانی و تطابق ستون‌ها بین تمام vintageها."""
    keys = sorted(vintages.keys())
    ref_cols = list(vintages[keys[0]][0].columns)
    rows = []
    for k in keys:
        df, _, _ = vintages[k]
        cols = list(df.columns)
        rows.append(
            {
                "vintage": k,
                "n_rows": len(df),
                "n_cols": len(cols),
                "start_date": df.index.min(),
                "end_date": df.index.max(),
                "added_cols": list(set(cols) - set(ref_cols)),
                "removed_cols": list(set(ref_cols) - set(cols)),
                "total_nans": int(df.isna().sum().sum()),
            }
        )
    return pd.DataFrame(rows)


def compute_revisions_summary(
    vintages: Dict[str, Tuple[pd.DataFrame, pd.Series, Optional[pd.Series]]],
    old_key: str,
    new_key: str,
    tail_window: int = 24,
) -> pd.DataFrame:
    """
    محاسبه میزان بازبینی (revision) بین دو vintage روی تاریخ‌های مشترک.
    tail_window: تعداد مشاهدات اخیر برای تمرکز روی بازبینی‌های کوتاه‌مدت.
    """
    df_old = vintages[old_key][0]
    df_new = vintages[new_key][0]

    common_idx = df_old.index.intersection(df_new.index).sort_values()
    if tail_window is not None:
        common_idx = common_idx[-tail_window:]
    common_cols = df_old.columns.intersection(df_new.columns)

    diff = df_new.loc[common_idx, common_cols] - df_old.loc[common_idx, common_cols]
    summary = pd.DataFrame(
        {
            "max_abs_rev": diff.abs().max(),
            "mean_abs_rev": diff.abs().mean(),
            "n_revised_obs": (diff.abs() > 1e-8).sum(),
        }
    )
    return summary.sort_values("mean_abs_rev", ascending=False)


def missingness_profile(df: pd.DataFrame) -> pd.DataFrame:
    """تفکیک مقادیر گمشده میانی از Ragged Edge (انتهای سری) برای هر متغیر."""
    rows = []
    n = len(df)
    for col in df.columns:
        s = df[col]
        first_valid = s.first_valid_index()
        last_valid = s.last_valid_index()

        if first_valid is None:
            rows.append(
                {
                    "variable": col,
                    "total_nan": n,
                    "pct_nan": 100.0,
                    "leading_nan": n,
                    "internal_nan": 0,
                    "ragged_edge_nan": 0,
                    "first_valid": pd.NaT,
                    "last_valid": pd.NaT,
                }
            )
            continue

        loc_first = df.index.get_loc(first_valid)
        loc_last = df.index.get_loc(last_valid)
        leading_nan = loc_first
        ragged_edge_nan = (n - 1) - loc_last
        internal_nan = int(s.iloc[loc_first : loc_last + 1].isna().sum())
        total_nan = int(s.isna().sum())

        rows.append(
            {
                "variable": col,
                "total_nan": total_nan,
                "pct_nan": round(100.0 * total_nan / n, 2),
                "leading_nan": leading_nan,
                "internal_nan": internal_nan,
                "ragged_edge_nan": ragged_edge_nan,
                "first_valid": first_valid,
                "last_valid": last_valid,
            }
        )
    return pd.DataFrame(rows).sort_values("pct_nan", ascending=False)


def robust_descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    """آمار توصیفی مقاوم (میانه، IQR، چولگی، کشیدگی و تعداد نقاط پرت 3-سیگما)."""
    rows = []
    for col in df.columns:
        s = df[col].dropna()
        if len(s) < 5:
            continue
        q25, q50, q75 = np.percentile(s, [25, 50, 75])
        iqr = q75 - q25
        mean = s.mean()
        std = s.std(ddof=1)
        n_outliers_3std = int(((s - mean).abs() > 3 * std).sum()) if std > 0 else 0
        rows.append(
            {
                "variable": col,
                "n_obs": len(s),
                "mean": mean,
                "std": std,
                "min": s.min(),
                "q25": q25,
                "median": q50,
                "q75": q75,
                "max": s.max(),
                "iqr": iqr,
                "skewness": stats.skew(s),
                "kurtosis_excess": stats.kurtosis(s),
                "n_outliers_3std": n_outliers_3std,
            }
        )
    return pd.DataFrame(rows).set_index("variable")


def adf_stationarity_test(df: pd.DataFrame, max_lags: int = 12) -> pd.DataFrame:
    """اجرای آزمون ریشه واحد ADF روی تمام متغیرها."""
    rows = []
    for col in df.columns:
        s = df[col].dropna()
        if len(s) < 30:
            rows.append(
                {
                    "variable": col,
                    "n_obs": len(s),
                    "adf_stat": np.nan,
                    "p_value": np.nan,
                    "is_stationary_5pct": False,
                }
            )
            continue
        try:
            res = adfuller(s, maxlag=min(max_lags, len(s) // 4), autolag="AIC")
            rows.append(
                {
                    "variable": col,
                    "n_obs": len(s),
                    "adf_stat": res[0],
                    "p_value": res[1],
                    "is_stationary_5pct": res[1] < 0.05,
                }
            )
        except Exception:
            rows.append(
                {
                    "variable": col,
                    "n_obs": len(s),
                    "adf_stat": np.nan,
                    "p_value": np.nan,
                    "is_stationary_5pct": False,
                }
            )
    return pd.DataFrame(rows).set_index("variable")
