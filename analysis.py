"""Statistical analysis and data utilities for the River Water Quality Dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd

RIVER_SECTIONS: list[str] = [
    "A1_headwaters",
    "A2_upper_course",
    "A3_middle_course",
    "A4_lower_course",
    "A5_mouth",
]

SEASONS: list[str] = ["spring", "summer", "autumn", "winter"]

SECTION_LABELS: dict[str, str] = {
    "A1_headwaters": "A1 Headwaters",
    "A2_upper_course": "A2 Upper Course",
    "A3_middle_course": "A3 Middle Course",
    "A4_lower_course": "A4 Lower Course",
    "A5_mouth": "A5 Mouth",
}

SEASON_LABELS: dict[str, str] = {
    "spring": "Spring",
    "summer": "Summer",
    "autumn": "Autumn",
    "winter": "Winter",
}

PARAMETER_LABELS: dict[str, str] = {
    "oxygen_mgL": "Dissolved Oxygen (mg/L)",
    "nitrate_mgL": "Nitrate (mg/L)",
}

REQUIRED_COLUMNS: set[str] = {"river_section", "saison", "nitrate_mgL", "oxygen_mgL"}


def load_water_quality_data(source: str | Path | Any) -> pd.DataFrame:
    """Load and clean river water quality data from a semicolon- or comma-delimited CSV."""
    df = pd.read_csv(source, sep=";")
    if len(df.columns) == 1:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, sep=",")

    df.columns = [str(col).replace('"', "").strip() for col in df.columns]

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.replace('"', "", regex=False).str.strip()

    for num_col in ("nitrate_mgL", "oxygen_mgL"):
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")

    df = df.dropna(subset=["river_section", "saison", "nitrate_mgL", "oxygen_mgL"]).copy()

    # Keep canonical ordering when values match known categories
    extra_sections = [s for s in df["river_section"].unique() if s not in RIVER_SECTIONS]
    section_order = [s for s in RIVER_SECTIONS if s in set(df["river_section"])] + extra_sections
    df["river_section"] = pd.Categorical(df["river_section"], categories=section_order, ordered=True)

    extra_seasons = [s for s in df["saison"].unique() if s not in SEASONS]
    season_order = [s for s in SEASONS if s in set(df["saison"])] + extra_seasons
    df["saison"] = pd.Categorical(df["saison"], categories=season_order, ordered=True)

    df["section_label"] = df["river_section"].astype(str).map(
        lambda v: SECTION_LABELS.get(v, v.replace("_", " ").title())
    )
    df["season_label"] = df["saison"].astype(str).map(
        lambda v: SEASON_LABELS.get(v, v.title())
    )
    return df


def compute_overall_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute summary statistics for oxygen and nitrate concentrations."""
    stats_df = df[["oxygen_mgL", "nitrate_mgL"]].agg(
        ["count", "mean", "std", "median", "min", "max"]
    )
    stats_df.columns = ["Dissolved Oxygen (mg/L)", "Nitrate (mg/L)"]
    return stats_df


def compute_grouped_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics grouped by season and river section."""
    grouped = (
        df.groupby(["saison", "river_section"], observed=True)[["oxygen_mgL", "nitrate_mgL"]]
        .agg(["count", "mean", "std", "min", "max"])
        .reset_index()
    )
    grouped.columns = [
        "Season",
        "River Section",
        "O₂ Count",
        "O₂ Mean",
        "O₂ Std",
        "O₂ Min",
        "O₂ Max",
        "NO₃ Count",
        "NO₃ Mean",
        "NO₃ Std",
        "NO₃ Min",
        "NO₃ Max",
    ]
    grouped["Season"] = grouped["Season"].astype(str).map(lambda s: SEASON_LABELS.get(s, s.title()))
    grouped["River Section"] = grouped["River Section"].astype(str).map(
        lambda s: SECTION_LABELS.get(s, s)
    )
    return grouped


def run_seasonal_comparison(
    df: pd.DataFrame,
    param: str,
    season_a: str = "spring",
    season_b: str = "autumn",
    alpha: float = 0.075,
) -> dict[str, Any]:
    """Compare two seasons using Shapiro-Wilk normality, Levene variance, and T-test or Mann-Whitney U."""
    series_a = df.loc[df["saison"].astype(str) == season_a, param].dropna()
    series_b = df.loc[df["saison"].astype(str) == season_b, param].dropna()

    if len(series_a) < 3 or len(series_b) < 3:
        raise ValueError(
            f"Need at least 3 samples per season to run hypothesis tests "
            f"({season_a}: {len(series_a)}, {season_b}: {len(series_b)})."
        )

    shapiro_a = stats.shapiro(series_a)
    shapiro_b = stats.shapiro(series_b)
    levene = stats.levene(series_a, series_b)

    both_normal = shapiro_a.pvalue > alpha and shapiro_b.pvalue > alpha
    if both_normal:
        equal_var = bool(levene.pvalue > alpha)
        test_stat, p_val = stats.ttest_ind(series_a, series_b, equal_var=equal_var)
        test_name = "Two-sample T-test" if equal_var else "Welch's T-test"
    else:
        equal_var = None
        test_stat, p_val = stats.mannwhitneyu(series_a, series_b, alternative="two-sided")
        test_name = "Mann-Whitney U test"

    return {
        "param": param,
        "season_a": season_a,
        "season_b": season_b,
        "n_a": int(len(series_a)),
        "n_b": int(len(series_b)),
        "mean_a": float(series_a.mean()),
        "mean_b": float(series_b.mean()),
        "median_a": float(series_a.median()),
        "median_b": float(series_b.median()),
        "std_a": float(series_a.std(ddof=1)),
        "std_b": float(series_b.std(ddof=1)),
        "shapiro_a_p": float(shapiro_a.pvalue),
        "shapiro_b_p": float(shapiro_b.pvalue),
        "levene_p": float(levene.pvalue),
        "both_normal": bool(both_normal),
        "equal_var": equal_var,
        "test_name": test_name,
        "statistic": float(test_stat),
        "p_value": float(p_val),
        "alpha": float(alpha),
        "significant": bool(p_val < alpha),
    }


def run_section_anova(
    df: pd.DataFrame,
    param: str,
    alpha: float = 0.075,
) -> dict[str, Any]:
    """Run one-way ANOVA across river sections and post-hoc Tukey HSD pairwise comparisons."""
    sub = df[[param, "river_section"]].dropna().copy()
    sub["river_section"] = sub["river_section"].astype(str)
    n_groups = sub["river_section"].nunique()
    if n_groups < 2:
        raise ValueError("Select at least 2 river sections to run ANOVA and Tukey HSD.")

    model = ols(f"{param} ~ C(river_section)", data=sub).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)

    f_stat = float(anova_table["F"].iloc[0])
    p_value = float(anova_table["PR(>F)"].iloc[0])

    tukey = pairwise_tukeyhsd(endog=sub[param], groups=sub["river_section"], alpha=alpha)
    raw_rows = tukey._results_table.data
    tukey_df = pd.DataFrame(raw_rows[1:], columns=raw_rows[0])
    for col in ("meandiff", "p-adj", "lower", "upper"):
        tukey_df[col] = pd.to_numeric(tukey_df[col])
    tukey_df["reject"] = tukey_df["reject"].astype(bool)
    tukey_df["pair"] = (
        tukey_df["group1"].map(lambda s: SECTION_LABELS.get(s, s))
        + " vs. "
        + tukey_df["group2"].map(lambda s: SECTION_LABELS.get(s, s))
    )

    return {
        "param": param,
        "anova_table": anova_table,
        "f_stat": f_stat,
        "p_value": p_value,
        "ss_between": float(anova_table["sum_sq"].iloc[0]),
        "ss_residual": float(anova_table["sum_sq"].iloc[1]),
        "df_between": int(anova_table["df"].iloc[0]),
        "df_residual": int(anova_table["df"].iloc[1]),
        "alpha": float(alpha),
        "significant": bool(p_value < alpha),
        "tukey_df": tukey_df,
    }


def compute_section_correlations(
    df: pd.DataFrame,
    season: str | None = None,
) -> pd.DataFrame:
    """Compute Pearson correlation and linear fit between oxygen and nitrate per river section."""
    filtered = df if season is None or season == "all" else df[df["saison"].astype(str) == season]
    rows: list[dict[str, Any]] = []

    present_sections = [s for s in RIVER_SECTIONS if s in set(filtered["river_section"].astype(str))]
    for section in present_sections:
        sec_df = filtered[filtered["river_section"].astype(str) == section].dropna(
            subset=["oxygen_mgL", "nitrate_mgL"]
        )
        n = len(sec_df)
        if n > 2 and sec_df["oxygen_mgL"].nunique() > 1 and sec_df["nitrate_mgL"].nunique() > 1:
            r, p_val = stats.pearsonr(sec_df["oxygen_mgL"], sec_df["nitrate_mgL"])
            slope, intercept = np.polyfit(sec_df["oxygen_mgL"], sec_df["nitrate_mgL"], 1)
        else:
            r, p_val, slope, intercept = np.nan, np.nan, np.nan, np.nan

        rows.append(
            {
                "river_section": section,
                "section_label": SECTION_LABELS.get(section, section),
                "n": int(n),
                "pearson_r": float(r) if not np.isnan(r) else np.nan,
                "p_value": float(p_val) if not np.isnan(p_val) else np.nan,
                "slope": float(slope) if not np.isnan(slope) else np.nan,
                "intercept": float(intercept) if not np.isnan(intercept) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run_interaction_regression(df: pd.DataFrame, alpha: float = 0.075) -> dict[str, Any]:
    """Fit an OLS regression model predicting nitrate_mgL from oxygen, season, and river section."""
    sub = df[["nitrate_mgL", "oxygen_mgL", "saison", "river_section"]].dropna().copy()
    sub["saison"] = sub["saison"].astype(str)
    sub["river_section"] = sub["river_section"].astype(str)

    n_seasons = sub["saison"].nunique()
    n_sections = sub["river_section"].nunique()

    if len(sub) < 12:
        raise ValueError("Not enough observations to fit the OLS regression model.")

    # Use alphabetical/reference coding matching C(...) in statsmodels notebook when all levels exist
    if n_seasons > 1 and n_sections > 1:
        formula = "nitrate_mgL ~ oxygen_mgL * C(saison) + C(river_section)"
    elif n_seasons > 1:
        formula = "nitrate_mgL ~ oxygen_mgL * C(saison)"
    elif n_sections > 1:
        formula = "nitrate_mgL ~ oxygen_mgL + C(river_section)"
    else:
        formula = "nitrate_mgL ~ oxygen_mgL"

    model = ols(formula, data=sub).fit()
    conf = model.conf_int()

    coef_df = pd.DataFrame(
        {
            "term": model.params.index,
            "coef": model.params.values,
            "std_err": model.bse.values,
            "t_stat": model.tvalues.values,
            "p_value": model.pvalues.values,
            "ci_low": conf[0].values,
            "ci_high": conf[1].values,
        }
    )
    coef_df["significant"] = coef_df["p_value"] < alpha

    diagnostics_df = pd.DataFrame(
        {
            "actual": sub["nitrate_mgL"].values,
            "predicted": model.fittedvalues.values,
            "residual": model.resid.values,
            "oxygen_mgL": sub["oxygen_mgL"].values,
            "saison": sub["saison"].values,
            "river_section": sub["river_section"].values,
        }
    )

    summary_metrics = {
        "formula": formula,
        "n_obs": int(model.nobs),
        "r2": float(model.rsquared),
        "adj_r2": float(model.rsquared_adj),
        "f_stat": float(model.fvalue),
        "f_pvalue": float(model.f_pvalue),
        "aic": float(model.aic),
        "bic": float(model.bic),
        "df_model": int(model.df_model),
        "df_resid": int(model.df_resid),
        "rmse": float(np.sqrt(np.mean(model.resid.values ** 2))),
    }

    return {
        "model": model,
        "summary_metrics": summary_metrics,
        "coef_df": coef_df,
        "diagnostics_df": diagnostics_df,
    }
