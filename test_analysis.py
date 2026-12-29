"""Tests for statistical parity with RiverDataset.ipynb and Streamlit AppTest smoke check."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from analysis import (
    compute_overall_stats,
    compute_section_correlations,
    load_water_quality_data,
    run_interaction_regression,
    run_seasonal_comparison,
    run_section_anova,
)

DATA_PATH = Path(__file__).resolve().parent / "waterquality.csv"
APP_PATH = Path(__file__).resolve().parent / "app.py"


def test_overall_stats_match_notebook():
    df = load_water_quality_data(DATA_PATH)
    assert len(df) == 900
    stats_df = compute_overall_stats(df)
    assert stats_df.loc["mean", "Dissolved Oxygen (mg/L)"] == pytest.approx(8.971169, rel=1e-5)
    assert stats_df.loc["mean", "Nitrate (mg/L)"] == pytest.approx(8.811672, rel=1e-5)


def test_seasonal_tests_match_notebook():
    df = load_water_quality_data(DATA_PATH)

    o2 = run_seasonal_comparison(df, param="oxygen_mgL", season_a="spring", season_b="autumn", alpha=0.075)
    assert o2["test_name"] == "Two-sample T-test"
    assert o2["statistic"] == pytest.approx(1.84700, abs=1e-4)
    assert o2["p_value"] == pytest.approx(0.06541, abs=1e-4)
    assert o2["significant"] is True

    no3 = run_seasonal_comparison(df, param="nitrate_mgL", season_a="spring", season_b="autumn", alpha=0.075)
    assert no3["test_name"] == "Mann-Whitney U test"
    assert no3["statistic"] == pytest.approx(29947.5, abs=1e-2)
    assert no3["p_value"] == pytest.approx(0.00078, abs=1e-4)
    assert no3["significant"] is True


def test_anova_and_tukey_match_notebook():
    df = load_water_quality_data(DATA_PATH)

    o2_anova = run_section_anova(df, param="oxygen_mgL", alpha=0.075)
    assert o2_anova["f_stat"] == pytest.approx(3.290107, rel=1e-4)
    assert o2_anova["p_value"] == pytest.approx(0.010895, abs=1e-5)
    assert int(o2_anova["tukey_df"]["reject"].sum()) == 1

    no3_anova = run_section_anova(df, param="nitrate_mgL", alpha=0.075)
    assert no3_anova["f_stat"] == pytest.approx(329.103722, rel=1e-4)
    assert int(no3_anova["tukey_df"]["reject"].sum()) == 10


def test_correlations_and_ols_match_notebook():
    df = load_water_quality_data(DATA_PATH)

    corr_spring = compute_section_correlations(df, season="spring")
    assert len(corr_spring) == 5
    assert (corr_spring["n"] == 45).all()

    reg = run_interaction_regression(df, alpha=0.075)
    metrics = reg["summary_metrics"]
    assert metrics["n_obs"] == 900
    assert metrics["r2"] == pytest.approx(0.758, abs=1e-3)
    assert metrics["adj_r2"] == pytest.approx(0.755, abs=1e-3)
    assert metrics["f_stat"] == pytest.approx(252.5, abs=0.2)
    assert metrics["aic"] == pytest.approx(3201.0, abs=1.0)


def test_streamlit_app_renders_without_errors():
    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.error) == 0
