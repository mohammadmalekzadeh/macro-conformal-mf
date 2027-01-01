import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from macro_mf.io.fred_loader import load_all_vintages
from macro_mf.preprocessing.transforms import transform_dataframe
from macro_mf.evaluation.eda_econometric import (
    econometric_diagnostics_table,
    regime_comparison_tests,
    granger_causality_to_target,
    build_aligned_md_quarterly,
)


def plot_distribution_with_normal(df: pd.DataFrame, cols: list, out_path: Path, title: str):
    avail = [c for c in cols if c in df.columns]
    if not avail:
        return
    n = len(avail)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.6))
    if n == 1:
        axes = [axes]
    for ax, c in zip(axes, avail):
        s = df[c].dropna()
        sns.histplot(s, kde=True, stat="density", ax=ax, bins=30, alpha=0.55)
        mu, sd = s.mean(), s.std()
        xs = np.linspace(s.min(), s.max(), 200)
        norm_pdf = (1 / (sd * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((xs - mu) / sd) ** 2)
        ax.plot(xs, norm_pdf, linestyle="--", linewidth=1.2, label="Normal fit")
        ax.set_title(c)
        ax.grid(True, alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle(title, y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_rolling_vol_and_corr(qd_df: pd.DataFrame, targets: list, out_path: Path, window: int = 20):
    avail = [t for t in targets if t in qd_df.columns]
    if not avail or "UNRATE" not in qd_df.columns:
        return
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True)
    for t in avail:
        rstd = qd_df[t].rolling(window).std()
        axes[0].plot(rstd.index, rstd.values, label=t, linewidth=1.2)
        if t != "UNRATE":
            rcorr = qd_df[t].rolling(window).corr(qd_df["UNRATE"])
            axes[1].plot(rcorr.index, rcorr.values, label=f"{t} vs UNRATE", linewidth=1.2)

    for ax in axes:
        ax.axvspan(pd.Timestamp("2007-12-01"), pd.Timestamp("2009-06-01"), alpha=0.14, color="gray")
        ax.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-06-01"), alpha=0.22, color="red")
        ax.grid(True, alpha=0.25)

    axes[0].set_title(f"Rolling Volatility ({window}Q Window)")
    axes[0].set_ylabel("Std. Dev.")
    axes[0].legend(ncol=len(avail), fontsize=8)

    axes[1].set_title(f"Rolling Correlation with UNRATE ({window}Q Window)")
    axes[1].set_ylabel("Pearson r")
    axes[1].axhline(0, linestyle="--", linewidth=0.8, color="black", alpha=0.6)
    axes[1].legend(ncol=len(avail), fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    raw_dir = ROOT / "data" / "raw"
    tbl_dir = ROOT / "outputs" / "tables" / "eda_econ"
    fig_dir = ROOT / "outputs" / "figures" / "eda_econ"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    md_vintages = load_all_vintages(raw_dir, frequency="MD")
    qd_vintages = load_all_vintages(raw_dir, frequency="QD")
    md_raw, md_tcode, _ = md_vintages[sorted(md_vintages.keys())[-1]]
    qd_raw, qd_tcode, _ = qd_vintages[sorted(qd_vintages.keys())[-1]]

    md_trans = transform_dataframe(md_raw, md_tcode)
    qd_trans = transform_dataframe(qd_raw, qd_tcode)

    qd_targets = ["GDPC1", "PCECTPI", "CPIAUCSL", "UNRATE"]
    md_predictors = ["INDPRO", "PAYEMS", "UNRATE", "CPIAUCSL", "PCEPI", "FEDFUNDS", "GS10", "S&P 500", "HOUST", "PERMIT"]

    # 1. جدول جامع آزمون‌های توصیفی و استنباطی اقتصادسنجی
    qd_diag = econometric_diagnostics_table(qd_trans, qd_targets + ["PCECC96", "GPDIC1"], max_lag=4)
    qd_diag.to_csv(tbl_dir / "QD_econometric_diagnostics.csv", index=False)

    md_diag = econometric_diagnostics_table(md_trans, md_predictors, max_lag=6)
    md_diag.to_csv(tbl_dir / "MD_econometric_diagnostics.csv", index=False)

    # 2. آزمون تغییر رژیم (Welch t-test & Levene variance test) در نقطه شکست 2020
    qd_regime = regime_comparison_tests(qd_trans, qd_targets + ["PCECC96", "GPDIC1"], break_date="2020-01-01")
    qd_regime.to_csv(tbl_dir / "QD_regime_shift_2020_tests.csv", index=False)

    # 3. هم‌ترازی MD -> QD و آزمون علیت گرنجر به سمت اهداف اصلی
    md_q, qd_q = build_aligned_md_quarterly(md_trans, qd_trans, md_predictors, agg="mean")
    granger_frames = []
    for tgt in ["GDPC1", "PCECTPI", "CPIAUCSL"]:
        if tgt in qd_q.columns:
            g_df = granger_causality_to_target(md_q, qd_q[tgt], md_predictors, max_lag=4)
            granger_frames.append(g_df)
    if granger_frames:
        granger_all = pd.concat(granger_frames, ignore_index=True)
        granger_all.to_csv(tbl_dir / "MD_to_QD_granger_causality.csv", index=False)

    # 4. مصورسازی‌های اقتصادمحور
    plot_distribution_with_normal(
        qd_trans,
        qd_targets,
        fig_dir / "QD_targets_distribution_vs_normal.png",
        "QD Key Macroeconomic Targets: Empirical Distribution vs Normal",
    )
    plot_rolling_vol_and_corr(
        qd_trans,
        qd_targets,
        fig_dir / "QD_rolling_volatility_and_corr.png",
        window=20,
    )

    print(f"تحلیل اقتصادمحور کامل شد.\nجداول: {tbl_dir}\nنمودارها: {fig_dir}")


if __name__ == "__main__":
    main()
