from pathlib import Path
from typing import List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def plot_target_series_with_shocks(
    df_trans: pd.DataFrame, targets: List[str], out_path: Path, title: str
) -> None:
    """رسم سری‌های کاندیدای هدف تبدیل‌شده همراه با هایلایت دوره‌های بحران (۲۰۰۸ و ۲۰۲۰)."""
    avail = [t for t in targets if t in df_trans.columns]
    if not avail:
        return
    fig, axes = plt.subplots(len(avail), 1, figsize=(11, 2.5 * len(avail)), sharex=True)
    if len(avail) == 1:
        axes = [axes]

    for ax, col in zip(axes, avail):
        s = df_trans[col].dropna()
        ax.plot(s.index, s.values, linewidth=1.0)
        ax.axvspan(pd.Timestamp("2007-12-01"), pd.Timestamp("2009-06-01"), alpha=0.18, label="GFC (2007-09)")
        ax.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-06-01"), alpha=0.25, label="COVID-19")
        ax.axhline(0, linestyle="--", linewidth=0.7, alpha=0.6)
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.25)
    axes[0].set_title(title)
    axes[-1].legend(loc="upper left", ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_correlation_heatmap(corr_mat: pd.DataFrame, out_path: Path, title: str) -> None:
    """رسم هیت‌مپ همبستگی بین متغیرهای کلیدی MD و اهداف QD."""
    if corr_mat.empty:
        return
    plt.figure(figsize=(9, 6))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_pca_scree(evr_df: pd.DataFrame, out_path: Path, title: str) -> None:
    """نمودار Scree و واریانس تجمعی مؤلفه‌های اصلی."""
    if evr_df.empty:
        return
    x = np.arange(len(evr_df))
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.bar(x, evr_df["explained_variance_ratio"], alpha=0.75, label="Individual EVR")
    ax1.set_xticks(x)
    ax1.set_xticklabels(evr_df["component"])
    ax1.set_ylabel("Explained Variance Ratio")
    ax1.set_title(title)
    ax1.grid(True, axis="y", alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(x, evr_df["cumulative_variance_ratio"], marker="o", linewidth=1.8, label="Cumulative EVR")
    ax2.set_ylabel("Cumulative EVR")
    ax2.set_ylim(0, 1.05)

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_missingness_top(miss_df: pd.DataFrame, out_path: Path, title: str, top_n: int = 20) -> None:
    """نمودار انباشته درصد NaN میانی، ابتدایی و Ragged Edge انتهایی برای متغیرهای پرنقص."""
    if miss_df.empty:
        return
    sub = miss_df.head(top_n).copy()
    n = max(sub["total_nan"].max(), 1)
    # تبدیل به درصد تقریبی نسبت به طول کل سری در صورت وجود ستون n_obs، در غیر این صورت استفاده از pct_nan
    y = np.arange(len(sub))
    plt.figure(figsize=(9, 6))
    plt.barh(y, sub["pct_nan"], alpha=0.8)
    plt.yticks(y, sub["variable"])
    plt.gca().invert_yaxis()
    plt.xlabel("Missingness (%)")
    plt.title(title)
    plt.grid(True, axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
