import numpy as np
import pandas as pd


def apply_tcode(series: pd.Series, tcode: float) -> pd.Series:
    """
    اعمال تبدیل استاندارد FRED روی یک سری زمانی:
    1: بدون تغییر (level)
    2: تفاضل مرتبه اول (delta x)
    3: تفاضل مرتبه دوم (delta^2 x)
    4: لگاریتم طبیعی (log x)
    5: تفاضل مرتبه اول لگاریتم (delta log x)
    6: تفاضل مرتبه دوم لگاریتم (delta^2 log x)
    7: تفاضل درصد تغییر (delta (x_t / x_{t-1} - 1))
    """
    if pd.isna(tcode):
        return series.copy()

    tcode = int(tcode)
    x = series.astype(float).copy()
    tiny = 1e-6

    if tcode == 1:
        return x
    elif tcode == 2:
        return x.diff(1)
    elif tcode == 3:
        return x.diff(1).diff(1)
    elif tcode == 4:
        return np.log(x.where(x > tiny))
    elif tcode == 5:
        return np.log(x.where(x > tiny)).diff(1)
    elif tcode == 6:
        return np.log(x.where(x > tiny)).diff(1).diff(1)
    elif tcode == 7:
        pct = x.pct_change(1)
        return pct.diff(1)
    else:
        raise ValueError(f"کد تبدیل نامعتبر: {tcode}")

def transform_dataframe(df: pd.DataFrame, tcodes: pd.Series) -> pd.DataFrame:
    """اعمال کدهای تبدیل روی تمام ستون‌های یک دیتافریم بدون تکه‌تکه شدن حافظه."""
    cols = {
        col: apply_tcode(df[col], tcodes.get(col, np.nan))
        for col in df.columns
    }
    return pd.concat(cols, axis=1)
