import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from macro_mf.io.fred_loader import load_all_vintages
from macro_mf.preprocessing.transforms import transform_dataframe
from macro_mf.evaluation.eda_tools import missingness_profile
from macro_mf.evaluation.eda_deep import (
    categorize_fred_variables,
    top_target_correlations,
    pca_factor_diagnostics,
    md_to_qd_alignment_corr,
    rolling_regime_stability,
)
from macro_mf.evaluation.eda_plots import (
    plot_target_series_with_shocks,
    plot_correlation_heatmap,
    plot_pca_scree,
    plot_missingness_top,
)


def main():
    raw_dir = ROOT / "data" / "raw"
    tbl_dir = ROOT / "outputs" / "tables" / "eda_deep"
    fig_dir = ROOT / "outputs" / "figures" / "eda"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    md_vintages = load_all_vintages(raw_dir, frequency="MD")
    qd_vintages = load_all_vintages(raw_dir, frequency="QD")

    if not md_vintages or not qd_vintages:
        print("[ERROR] داده‌های MD یا QD در مسیر raw پیدا نشدند.")
        return

    md_key = sorted(md_vintages.keys())[-1]
    qd_key = sorted(qd_vintages.keys())[-1]

    md_raw, md_tcode, _ = md_vintages[md_key]
    qd_raw, qd_tcode, _ = qd_vintages[qd_key]

    md_trans = transform_dataframe(md_raw, md_tcode)
    qd_trans = transform_dataframe(qd_raw, qd_tcode)

    # 1. دسته‌بندی متغیرها، سلامت/Ragged Edge و PCA برای MD و QD
    for freq, raw_df, trans_df in [("MD", md_raw, md_trans), ("QD", qd_raw, qd_trans)]:
        cats = categorize_fred_variables(list(raw_df.columns))
        miss_df = missingness_profile(raw_df)
        miss_df["category"] = miss_df["variable"].map(cats)

        cat_summary = (
            miss_df.groupby("category")
            .agg(
                n_vars=("variable", "count"),
                mean_pct_nan=("pct_nan", "mean"),
                n_ragged_edge=("ragged_edge_nan", lambda s: int((s > 0).sum())),
                max_ragged_edge=("ragged_edge_nan", "max"),
            )
            .sort_values("n_vars", ascending=False)
        )
        cat_summary.to_csv(tbl_dir / f"{freq}_category_summary.csv")
        plot_missingness_top(
            miss_df,
            fig_dir / f"{freq}_top_missingness.png",
            f"Top 20 Missingness - {freq}",
        )

        evr_df, loadings_df = pca_factor_diagnostics(trans_df, n_components=10)
        evr_df.to_csv(tbl_dir / f"{freq}_pca_evr.csv", index=False)
        loadings_df.to_csv(tbl_dir / f"{freq}_pca_loadings.csv")
        plot_pca_scree(
            evr_df,
            fig_dir / f"{freq}_pca_scree.png",
            f"PCA Explained Variance - {freq}",
        )

    # 2. قوی‌ترین همبستگی‌ها با کاندیداهای هدف در QD
    qd_targets = ["GDPC1", "PCECTPI", "CPIAUCSL", "UNRATE", "PCECC96", "GPDIC1"]
    top_corr_qd = top_target_correlations(qd_trans, qd_targets, top_k=10)
    top_corr_qd.to_csv(tbl_dir / "QD_top_target_correlations.csv", index=False)

    # 3. هم‌ترازی زمانی MD -> QD (بدون تداخل ستون‌ها)
    md_anchors = [
        "INDPRO",
        "PAYEMS",
        "UNRATE",
        "CPIAUCSL",
        "PCEPI",
        "FEDFUNDS",
        "GS10",
        "S&P 500",
        "HOUST",
        "PERMIT",
    ]
    align_corr = md_to_qd_alignment_corr(
        md_trans, qd_trans, md_anchors, qd_targets, agg_method="mean"
    )
    if not align_corr.empty:
        align_corr.to_csv(tbl_dir / "MD_to_QD_alignment_corr.csv")
        plot_correlation_heatmap(
            align_corr,
            fig_dir / "MD_to_QD_alignment_corr.png",
            "MD (Quarterly Avg) vs QD Targets Correlation",
        )

    # 4. ناپایداری غلتشی و تغییر رژیم
    stab_qd = rolling_regime_stability(qd_trans, qd_targets, window=20)
    stab_qd.to_csv(tbl_dir / "QD_target_regime_stability.csv", index=False)

    stab_md = rolling_regime_stability(
        md_trans, ["INDPRO", "UNRATE", "CPIAUCSL", "PCEPI", "PAYEMS"], window=36
    )
    stab_md.to_csv(tbl_dir / "MD_anchor_regime_stability.csv", index=False)

    # 5. نمودار سری‌های هدف با هایلایت بحران‌ها
    plot_target_series_with_shocks(
        qd_trans,
        ["GDPC1", "PCECTPI", "CPIAUCSL", "UNRATE"],
        fig_dir / "QD_candidate_targets_shocks.png",
        "QD Candidate Targets (Transformed) with Crisis Shocks",
    )

    print(f"تحلیل عمیق کامل شد. جداول در {tbl_dir} و نمودارها در {fig_dir} ذخیره شدند.")


if __name__ == "__main__":
    main()
