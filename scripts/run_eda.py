import sys
from pathlib import Path
import pandas as pd

# افزودن مسیر src به sys.path برای ایمپورت تمیز
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from macro_mf.io.fred_loader import load_all_vintages
from macro_mf.preprocessing.transforms import transform_dataframe
from macro_mf.evaluation.eda_tools import (
    check_vintage_schema,
    compute_revisions_summary,
    missingness_profile,
    robust_descriptive_stats,
    adf_stationarity_test,
)


def main():
    raw_dir = ROOT / "data" / "raw"
    out_dir = ROOT / "outputs" / "tables" / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)

    for freq in ["MD", "QD"]:
        print(f"\n{'='*50}\nشروع EDA برای FRED-{freq}\n{'='*50}")
        vintages = load_all_vintages(raw_dir, frequency=freq)
        if not vintages:
            print(f"[ERROR] هیچ فایلی برای {freq} پیدا نشد.")
            continue

        # 1. بررسی اسکیما بین تمام vintageها
        schema_df = check_vintage_schema(vintages)
        schema_df.to_csv(out_dir / f"{freq}_01_vintage_schema.csv", index=False)
        print(f"- اسکیمای {len(schema_df)} فایل بررسی و ذخیره شد.")

        # 2. بررسی بازبینی بین آخرین و یکی‌مانده‌به‌آخرین vintage
        keys = sorted(vintages.keys())
        if len(keys) >= 2:
            rev_df = compute_revisions_summary(
                vintages, old_key=keys[-2], new_key=keys[-1], tail_window=24
            )
            rev_df.to_csv(out_dir / f"{freq}_02_revisions_{keys[-2]}_vs_{keys[-1]}.csv")
            print(f"- گزارش بازبینی بین {keys[-2]} و {keys[-1]} ذخیره شد.")

        # استفاده از آخرین vintage برای تحلیل عمیق
        latest_key = keys[-1]
        df_raw, tcodes, _ = vintages[latest_key]

        # 3. پروفایل مقادیر گمشده و Ragged Edge
        miss_df = missingness_profile(df_raw)
        miss_df.to_csv(out_dir / f"{freq}_03_missingness_profile.csv", index=False)
        print(f"- پروفایل NaN و Ragged Edge برای {latest_key} ذخیره شد.")

        # 4. اعمال تبدیل‌های استاندارد FRED
        df_trans = transform_dataframe(df_raw, tcodes)
        tcodes.to_frame(name="tcode").to_csv(out_dir / f"{freq}_04_transform_codes.csv")

        # 5. آمار توصیفی مقاوم روی داده تبدیل‌شده
        desc_df = robust_descriptive_stats(df_trans)
        desc_df.to_csv(out_dir / f"{freq}_05_robust_descriptive_stats.csv")
        print(f"- آمار توصیفی مقاوم برای {len(desc_df)} متغیر ذخیره شد.")

        # 6. آزمون ایستایی ADF روی داده تبدیل‌شده
        max_lags = 12 if freq == "MD" else 8
        adf_df = adf_stationarity_test(df_trans, max_lags=max_lags)
        adf_df.to_csv(out_dir / f"{freq}_06_adf_stationarity.csv")
        n_stat = int(adf_df["is_stationary_5pct"].sum())
        print(f"- آزمون ایستایی ADF: {n_stat} از {len(adf_df)} متغیر در سطح 5% ایستا هستند.")

    print(f"\nتمام خروجی‌ها در مسیر ذخیره شدند:\n{out_dir}")


if __name__ == "__main__":
    main()
