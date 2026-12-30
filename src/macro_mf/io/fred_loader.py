from pathlib import Path
from typing import Dict, Tuple, Optional
import pandas as pd


def load_fred_md(filepath: Path) -> Tuple[pd.DataFrame, pd.Series]:
    """
    خواندن یک فایل vintage از FRED-MD.
    خروجی: (دیتافریم سری زمانی با ایندکس تاریخ، سری کدهای Transform)
    """
    raw = pd.read_csv(filepath)
    # ردیف اول بعد از هدر مربوط به Transform: است
    transform_row = raw.iloc[0, 1:].copy()
    transform_row.index = raw.columns[1:]
    transforms = pd.to_numeric(transform_row, errors="coerce")

    data = raw.iloc[1:].copy()
    data["sasdate"] = pd.to_datetime(data["sasdate"], format="%m/%d/%Y", errors="coerce")
    data = data.dropna(subset=["sasdate"]).set_index("sasdate").sort_index()
    data = data.apply(pd.to_numeric, errors="coerce")
    return data, transforms


def load_fred_qd(filepath: Path) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """
    خواندن یک فایل vintage از FRED-QD.
    خروجی: (دیتافریم سری زمانی، سری عوامل factors، سری کدهای transform)
    """
    raw = pd.read_csv(filepath)
    factors_row = raw.iloc[0, 1:].copy()
    factors_row.index = raw.columns[1:]
    factors = pd.to_numeric(factors_row, errors="coerce")

    transform_row = raw.iloc[1, 1:].copy()
    transform_row.index = raw.columns[1:]
    transforms = pd.to_numeric(transform_row, errors="coerce")

    data = raw.iloc[2:].copy()
    data["sasdate"] = pd.to_datetime(data["sasdate"], format="%m/%d/%Y", errors="coerce")
    data = data.dropna(subset=["sasdate"]).set_index("sasdate").sort_index()
    data = data.apply(pd.to_numeric, errors="coerce")
    return data, factors, transforms


def load_all_vintages(
    raw_dir: Path, frequency: str = "MD"
) -> Dict[str, Tuple[pd.DataFrame, pd.Series, Optional[pd.Series]]]:
    """
    بارگذاری تمام فایل‌های vintage در یک دیکشنری با کلید نام فایل (مثلا '2026-11-MD').
    """
    freq_dir = raw_dir / ("monthly" if frequency == "MD" else "quarterly")
    pattern = f"*-{frequency}.csv" if frequency == "MD" else f"*-{frequency}.csv"
    files = sorted(freq_dir.glob(pattern))
    # پشتیبانی از نام‌گذاری بدون خط تیره مثل 2026-11QD.csv
    if not files and frequency == "QD":
        files = sorted(freq_dir.glob("*QD.csv"))

    vintages = {}
    for f in files:
        if f.stat().st_size == 0:
            print(f"[WARNING] فایل خالی است و رد شد: {f.name}")
            continue
        key = f.stem
        if frequency == "MD":
            df, tcode = load_fred_md(f)
            vintages[key] = (df, tcode, None)
        else:
            df, factors, tcode = load_fred_qd(f)
            vintages[key] = (df, tcode, factors)
    return vintages
