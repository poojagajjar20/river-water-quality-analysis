"""HydroScope Analytics — River Water Quality Interactive Dashboard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from analysis import (
    PARAMETER_LABELS,
    RIVER_SECTIONS,
    SEASON_LABELS,
    SEASONS,
    SECTION_LABELS,
    compute_grouped_stats,
    compute_overall_stats,
    compute_section_correlations,
    load_water_quality_data,
    run_interaction_regression,
    run_seasonal_comparison,
    run_section_anova,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="HydroScope | River Water Quality Analytics",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

SEASON_COLORS: dict[str, str] = {
    "Spring": "#10B981",
    "Summer": "#F59E0B",
    "Autumn": "#EF4444",
    "Winter": "#3B82F6",
}

SECTION_COLORS: dict[str, str] = {
    "A1 Headwaters": "#0284C7",
    "A2 Upper Course": "#0EA5E9",
    "A3 Middle Course": "#14B8A6",
    "A4 Lower Course": "#F97316",
    "A5 Mouth": "#DC2626",
}

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, Segoe UI, sans-serif", color="#0F172A", size=12),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    margin=dict(t=48, b=36, l=48, r=24),
    hoverlabel=dict(bgcolor="#0F172A", font_color="#FFFFFF", font_size=12),
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #075985 55%, #0284C7 100%);
        border-radius: 16px;
        padding: 1.65rem 2rem;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px -5px rgba(2, 132, 199, 0.22);
    }
    .hero-eyebrow {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #BAE6FD;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0 0 0.45rem 0;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #E0F2FE;
        margin: 0 0 0.9rem 0;
        max-width: 860px;
        line-height: 1.5;
    }
    .hero-pills {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .hero-pill {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        border-radius: 999px;
        padding: 0.25rem 0.75rem;
        font-size: 0.78rem;
        font-weight: 600;
        color: #F0F9FF;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        height: 100%;
    }
    .kpi-accent-blue { border-top: 4px solid #0284C7; }
    .kpi-accent-orange { border-top: 4px solid #EA580C; }
    .kpi-accent-teal { border-top: 4px solid #0D9488; }
    .kpi-accent-indigo { border-top: 4px solid #4F46E5; }
    .kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.7rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #475569;
        margin-top: 0.35rem;
    }
    .stat-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .badge-sig {
        display: inline-block;
        background: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .badge-ns {
        display: inline-block;
        background: #F1F5F9;
        color: #475569;
        border: 1px solid #CBD5E1;
        border-radius: 999px;
        padding: 0.2rem 0.7rem;
        font-size: 0.76rem;
        font-weight: 700;
    }
    .insight-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0284C7;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.85rem;
    }
    .insight-card h4 {
        margin: 0 0 0.35rem 0;
        font-size: 1rem;
        color: #0F172A;
    }
    .insight-card p {
        margin: 0;
        font-size: 0.9rem;
        color: #334155;
        line-height: 1.55;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background: #FFFFFF;
        padding: 0.4rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .stTabs [aria-selected="true"] {
        background-color: #E0F2FE !important;
        color: #0369A1 !important;
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------
DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "waterquality.csv"


@st.cache_data(show_spinner=False)
def get_bundled_data() -> pd.DataFrame:
    return load_water_quality_data(DEFAULT_DATA_PATH)


def format_p_value(p: float) -> str:
    if p < 0.0001:
        return f"{p:.2e}"
    return f"{p:.5f}"


def kpi_card(label: str, value: str, subtitle: str, accent_class: str) -> str:
    return f"""
    <div class="kpi-card {accent_class}">
        <div class="kpi-label">{label}</div>
        <div class="kpi-value">{value}</div>
        <div class="kpi-sub">{subtitle}</div>
    </div>
    """


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🌊 HydroScope Analytics")
    st.caption("River Water Quality Monitoring & Statistical Suite")
    st.divider()

    uploaded_file = st.file_uploader(
        "Upload custom CSV (optional)",
        type=["csv"],
        help="Expects columns: river_section, saison, nitrate_mgL, oxygen_mgL",
    )

    if uploaded_file is not None:
        try:
            raw_df = load_water_quality_data(uploaded_file)
            data_source_label = f"Uploaded: {uploaded_file.name}"
        except Exception as exc:
            st.error(f"Could not parse uploaded CSV: {exc}")
            raw_df = get_bundled_data()
            data_source_label = "Bundled: waterquality.csv"
    else:
        raw_df = get_bundled_data()
        data_source_label = "Bundled: waterquality.csv"

    available_seasons = [str(s) for s in raw_df["saison"].cat.categories]
    available_sections = [str(s) for s in raw_df["river_section"].cat.categories]

    selected_seasons = st.multiselect(
        "Seasons",
        options=available_seasons,
        default=available_seasons,
        format_func=lambda s: SEASON_LABELS.get(s, s.title()),
    )

    selected_sections = st.multiselect(
        "River Sections (Upstream → Downstream)",
        options=available_sections,
        default=available_sections,
        format_func=lambda s: SECTION_LABELS.get(s, s),
    )

    alpha = st.slider(
        "Significance Threshold (α)",
        min_value=0.01,
        max_value=0.10,
        value=0.075,
        step=0.005,
        format="%.3f",
        help="Default α = 0.075 matches the original notebook analysis.",
    )

    st.divider()
    st.caption(f"Source: `{data_source_label}`")

filtered_df = raw_df[
    raw_df["saison"].astype(str).isin(selected_seasons)
    & raw_df["river_section"].astype(str).isin(selected_sections)
].copy()

# ---------------------------------------------------------------------------
# Hero Banner & KPI Cards
# ---------------------------------------------------------------------------
n_obs = len(filtered_df)
n_seasons = filtered_df["saison"].astype(str).nunique()
n_sections = filtered_df["river_section"].astype(str).nunique()

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-eyebrow">Environmental Data Science • Spatial & Seasonal Hydrochemistry</div>
        <div class="hero-title">River Water Quality Analytics Dashboard</div>
        <div class="hero-subtitle">
            Interactive exploration of dissolved oxygen and nitrate dynamics from river headwaters (A1)
            to mouth (A5), combining hypothesis testing, ANOVA/Tukey HSD, Pearson correlations, and OLS interaction modeling.
        </div>
        <div class="hero-pills">
            <span class="hero-pill">📊 {n_obs:,} Observations</span>
            <span class="hero-pill">🗓️ {n_seasons} Seasons</span>
            <span class="hero-pill">📍 {n_sections} River Sections</span>
            <span class="hero-pill">⚖️ α = {alpha:.3f}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered_df.empty:
    st.warning("No observations match the current sidebar filters. Select at least one season and one river section.")
    st.stop()

o2_mean = filtered_df["oxygen_mgL"].mean()
o2_min, o2_max = filtered_df["oxygen_mgL"].min(), filtered_df["oxygen_mgL"].max()
no3_mean = filtered_df["nitrate_mgL"].mean()
no3_min, no3_max = filtered_df["nitrate_mgL"].min(), filtered_df["nitrate_mgL"].max()

# Downstream gradient metric (A1 vs A5 when present, else first vs last selected section)
present_ordered = [s for s in available_sections if s in set(filtered_df["river_section"].astype(str))]
if len(present_ordered) >= 2:
    up_sec, down_sec = present_ordered[0], present_ordered[-1]
    up_no3 = filtered_df.loc[filtered_df["river_section"].astype(str) == up_sec, "nitrate_mgL"].mean()
    down_no3 = filtered_df.loc[filtered_df["river_section"].astype(str) == down_sec, "nitrate_mgL"].mean()
    delta_no3 = down_no3 - up_no3
    pct_no3 = (delta_no3 / up_no3 * 100.0) if up_no3 else 0.0
    gradient_val = f"+{delta_no3:.2f} mg/L"
    gradient_sub = (
        f"+{pct_no3:.0f}% from {SECTION_LABELS.get(up_sec, up_sec)} "
        f"to {SECTION_LABELS.get(down_sec, down_sec)}"
    )
else:
    gradient_val = "N/A"
    gradient_sub = "Select ≥ 2 river sections"

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        kpi_card(
            "Mean Dissolved Oxygen",
            f"{o2_mean:.2f} mg/L",
            f"Range: {o2_min:.2f} – {o2_max:.2f} mg/L",
            "kpi-accent-blue",
        ),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        kpi_card(
            "Mean Nitrate (NO₃)",
            f"{no3_mean:.2f} mg/L",
            f"Range: {no3_min:.2f} – {no3_max:.2f} mg/L",
            "kpi-accent-orange",
        ),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        kpi_card(
            "Downstream Nitrate Surge",
            gradient_val,
            gradient_sub,
            "kpi-accent-teal",
        ),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        kpi_card(
            "Active Sample Coverage",
            f"{n_obs:,} / {len(raw_df):,}",
            f"{n_seasons} seasons × {n_sections} sections",
            "kpi-accent-indigo",
        ),
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Main Dashboard Tabs
# ---------------------------------------------------------------------------
tab_overview, tab_seasonal, tab_anova, tab_corr, tab_model = st.tabs(
    [
        "📊 Overview & Distributions",
        "🧪 Seasonal Tests",
        "📍 Spatial ANOVA & Tukey",
        "🔗 O₂–NO₃ Correlations",
        "📈 OLS Model & Insights",
    ]
)

# ===========================================================================
# TAB 1: OVERVIEW & DISTRIBUTIONS
# ===========================================================================
with tab_overview:
    st.subheader("Downstream Spatial Profiles by Season")
    st.caption("Mean concentrations across river sections from headwaters to mouth.")

    profile_df = (
        filtered_df.groupby(["season_label", "section_label"], observed=True)[["oxygen_mgL", "nitrate_mgL"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    profile_df.columns = ["Season", "River Section", "o2_mean", "o2_std", "no3_mean", "no3_std"]

    col_prof1, col_prof2 = st.columns(2)
    with col_prof1:
        fig_prof_no3 = px.line(
            profile_df,
            x="River Section",
            y="no3_mean",
            color="Season",
            markers=True,
            error_y="no3_std",
            color_discrete_map=SEASON_COLORS,
            title="Nitrate Accumulation Downstream (±1 SD)",
            labels={"no3_mean": "Nitrate (mg/L)", "River Section": ""},
        )
        fig_prof_no3.update_layout(**PLOTLY_LAYOUT, legend_title_text="Season")
        fig_prof_no3.update_traces(line=dict(width=2.6), marker=dict(size=8))
        st.plotly_chart(fig_prof_no3, width="stretch")

    with col_prof2:
        fig_prof_o2 = px.line(
            profile_df,
            x="River Section",
            y="o2_mean",
            color="Season",
            markers=True,
            error_y="o2_std",
            color_discrete_map=SEASON_COLORS,
            title="Dissolved Oxygen Profile Downstream (±1 SD)",
            labels={"o2_mean": "Dissolved Oxygen (mg/L)", "River Section": ""},
        )
        fig_prof_o2.update_layout(**PLOTLY_LAYOUT, legend_title_text="Season")
        fig_prof_o2.update_traces(line=dict(width=2.6), marker=dict(size=8))
        st.plotly_chart(fig_prof_o2, width="stretch")

    st.divider()
    ctrl_col1, ctrl_col2 = st.columns([3, 1])
    with ctrl_col1:
        st.subheader("Distribution Explorer")
    with ctrl_col2:
        dist_style = st.radio(
            "Plot Type",
            options=["Box Plot", "Violin Plot"],
            horizontal=True,
            label_visibility="collapsed",
        )

    def make_dist_fig(df_in: pd.DataFrame, x_col: str, y_col: str, color_map: dict[str, str], title: str, y_label: str) -> go.Figure:
        if dist_style == "Box Plot":
            fig = px.box(
                df_in,
                x=x_col,
                y=y_col,
                color=x_col,
                color_discrete_map=color_map,
                points="outliers",
                title=title,
                labels={x_col: "", y_col: y_label},
            )
        else:
            fig = px.violin(
                df_in,
                x=x_col,
                y=y_col,
                color=x_col,
                color_discrete_map=color_map,
                box=True,
                points="outliers",
                title=title,
                labels={x_col: "", y_col: y_label},
            )
        fig.update_layout(**PLOTLY_LAYOUT, showlegend=False)
        return fig

    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(
            make_dist_fig(
                filtered_df,
                "season_label",
                "oxygen_mgL",
                SEASON_COLORS,
                "Dissolved Oxygen by Season",
                "Oxygen (mg/L)",
            ),
            width="stretch",
        )
    with d2:
        st.plotly_chart(
            make_dist_fig(
                filtered_df,
                "season_label",
                "nitrate_mgL",
                SEASON_COLORS,
                "Nitrate Concentration by Season",
                "Nitrate (mg/L)",
            ),
            width="stretch",
        )

    d3, d4 = st.columns(2)
    with d3:
        st.plotly_chart(
            make_dist_fig(
                filtered_df,
                "section_label",
                "oxygen_mgL",
                SECTION_COLORS,
                "Dissolved Oxygen by River Section",
                "Oxygen (mg/L)",
            ),
            width="stretch",
        )
    with d4:
        st.plotly_chart(
            make_dist_fig(
                filtered_df,
                "section_label",
                "nitrate_mgL",
                SECTION_COLORS,
                "Nitrate Concentration by River Section",
                "Nitrate (mg/L)",
            ),
            width="stretch",
        )

    st.divider()
    st.subheader("Season × River Section Mean Matrix")
    h1, h2 = st.columns(2)

    pivot_o2 = filtered_df.pivot_table(
        index="season_label", columns="section_label", values="oxygen_mgL", aggfunc="mean", observed=True
    )
    pivot_no3 = filtered_df.pivot_table(
        index="season_label", columns="section_label", values="nitrate_mgL", aggfunc="mean", observed=True
    )

    with h1:
        fig_hm_o2 = px.imshow(
            pivot_o2,
            text_auto=".2f",
            color_continuous_scale="Blues",
            aspect="auto",
            title="Mean Dissolved Oxygen (mg/L)",
            labels=dict(x="", y="", color="mg/L"),
        )
        fig_hm_o2.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_hm_o2, width="stretch")

    with h2:
        fig_hm_no3 = px.imshow(
            pivot_no3,
            text_auto=".2f",
            color_continuous_scale="OrRd",
            aspect="auto",
            title="Mean Nitrate Concentration (mg/L)",
            labels=dict(x="", y="", color="mg/L"),
        )
        fig_hm_no3.update_layout(**PLOTLY_LAYOUT)
        st.plotly_chart(fig_hm_no3, width="stretch")

    with st.expander("📋 View Descriptive Statistics & Raw Data Table"):
        st.markdown("**Overall Summary**")
        st.dataframe(compute_overall_stats(filtered_df).style.format("{:.3f}"), width="stretch")
        st.markdown("**Grouped by Season & River Section**")
        grouped_tbl = compute_grouped_stats(filtered_df)
        num_cols = [c for c in grouped_tbl.columns if c not in ("Season", "River Section", "O₂ Count", "NO₃ Count")]
        st.dataframe(
            grouped_tbl.style.format({c: "{:.3f}" for c in num_cols}),
            width="stretch",
            hide_index=True,
        )
        csv_bytes = filtered_df.drop(columns=["section_label", "season_label"]).to_csv(index=False, sep=";").encode("utf-8")
        st.download_button(
            label="⬇️ Download Filtered Dataset (CSV)",
            data=csv_bytes,
            file_name="waterquality_filtered.csv",
            mime="text/csv",
        )


# ===========================================================================
# TAB 2: SEASONAL HYPOTHESIS TESTS
# ===========================================================================
with tab_seasonal:
    st.subheader("Two-Season Hypothesis Testing")
    st.caption(
        "Automatically checks Shapiro-Wilk normality and Levene's homogeneity of variance to select "
        "either a Two-sample T-test (parametric) or Mann-Whitney U test (non-parametric)."
    )

    avail_test_seasons = [s for s in available_seasons if s in set(filtered_df["saison"].astype(str))]
    if len(avail_test_seasons) < 2:
        st.info("Select at least 2 seasons in the sidebar to compare seasonal distributions.")
    else:
        default_a_idx = avail_test_seasons.index("spring") if "spring" in avail_test_seasons else 0
        default_b_idx = avail_test_seasons.index("autumn") if "autumn" in avail_test_seasons else (1 if len(avail_test_seasons) > 1 else 0)

        sc1, sc2, _ = st.columns([1, 1, 2])
        with sc1:
            season_a = st.selectbox(
                "Season A",
                options=avail_test_seasons,
                index=default_a_idx,
                format_func=lambda s: SEASON_LABELS.get(s, s.title()),
            )
        with sc2:
            season_b = st.selectbox(
                "Season B",
                options=avail_test_seasons,
                index=default_b_idx,
                format_func=lambda s: SEASON_LABELS.get(s, s.title()),
            )

        if season_a == season_b:
            st.warning("Please choose two different seasons for comparison.")
        else:
            col_o2, col_no3 = st.columns(2)
            for col_container, param_key in [(col_o2, "oxygen_mgL"), (col_no3, "nitrate_mgL")]:
                with col_container:
                    try:
                        res = run_seasonal_comparison(
                            filtered_df, param=param_key, season_a=season_a, season_b=season_b, alpha=alpha
                        )
                        label_a = SEASON_LABELS.get(season_a, season_a.title())
                        label_b = SEASON_LABELS.get(season_b, season_b.title())
                        badge = (
                            f'<span class="badge-sig">Significant Difference (p &lt; {alpha:.3f})</span>'
                            if res["significant"]
                            else f'<span class="badge-ns">No Significant Difference (p ≥ {alpha:.3f})</span>'
                        )

                        st.markdown(
                            f"""
                            <div class="stat-card">
                                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.7rem;">
                                    <h4 style="margin:0;">{PARAMETER_LABELS[param_key]}</h4>
                                    {badge}
                                </div>
                                <p style="margin:0 0 0.7rem 0;color:#475569;font-size:0.88rem;">
                                    Selected Method: <strong>{res['test_name']}</strong>
                                    (Statistic = <code>{res['statistic']:,.3f}</code>,
                                    p-value = <code>{format_p_value(res['p_value'])}</code>)
                                </p>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        m1, m2, m3 = st.columns(3)
                        m1.metric(f"{label_a} Mean", f"{res['mean_a']:.3f}", f"SD {res['std_a']:.3f}")
                        m2.metric(f"{label_b} Mean", f"{res['mean_b']:.3f}", f"SD {res['std_b']:.3f}")
                        m3.metric("Test p-value", format_p_value(res["p_value"]), res["test_name"])

                        diag_tbl = pd.DataFrame(
                            [
                                {
                                    "Assumption Check": f"Shapiro-Wilk Normality ({label_a})",
                                    "p-value": format_p_value(res["shapiro_a_p"]),
                                    "Status (p > α)": "Normal" if res["shapiro_a_p"] > alpha else "Non-normal",
                                },
                                {
                                    "Assumption Check": f"Shapiro-Wilk Normality ({label_b})",
                                    "p-value": format_p_value(res["shapiro_b_p"]),
                                    "Status (p > α)": "Normal" if res["shapiro_b_p"] > alpha else "Non-normal",
                                },
                                {
                                    "Assumption Check": "Levene Variance Homogeneity",
                                    "p-value": format_p_value(res["levene_p"]),
                                    "Status (p > α)": "Equal Variance" if res["levene_p"] > alpha else "Unequal Variance",
                                },
                            ]
                        )
                        st.dataframe(diag_tbl, width="stretch", hide_index=True)

                        pair_df = filtered_df[filtered_df["saison"].astype(str).isin([season_a, season_b])]
                        fig_comp = px.histogram(
                            pair_df,
                            x=param_key,
                            color="season_label",
                            barmode="overlay",
                            nbins=26,
                            marginal="box",
                            opacity=0.65,
                            color_discrete_map=SEASON_COLORS,
                            title=f"{PARAMETER_LABELS[param_key]}: {label_a} vs. {label_b}",
                            labels={param_key: PARAMETER_LABELS[param_key], "season_label": "Season"},
                        )
                        fig_comp.update_layout(**PLOTLY_LAYOUT, legend_title_text="Season")
                        st.plotly_chart(fig_comp, width="stretch")
                    except ValueError as err:
                        st.warning(str(err))


# ===========================================================================
# TAB 3: SPATIAL ANOVA & TUKEY HSD
# ===========================================================================
with tab_anova:
    st.subheader("One-Way ANOVA & Post-Hoc Tukey HSD by River Section")
    st.caption("Evaluates whether water quality differs significantly across spatial zones from headwaters to mouth.")

    if filtered_df["river_section"].astype(str).nunique() < 2:
        st.info("Select at least 2 river sections in the sidebar to run ANOVA and Tukey HSD.")
    else:
        anova_param = st.radio(
            "Select Parameter to Analyze",
            options=["nitrate_mgL", "oxygen_mgL"],
            format_func=lambda p: PARAMETER_LABELS[p],
            horizontal=True,
        )

        anova_res = run_section_anova(filtered_df, param=anova_param, alpha=alpha)
        tukey_df = anova_res["tukey_df"]

        a1, a2, a3, a4 = st.columns(4)
        a1.metric("ANOVA F-Statistic", f"{anova_res['f_stat']:.2f}")
        a2.metric("ANOVA p-value", format_p_value(anova_res["p_value"]))
        a3.metric("SS Between / Residual", f"{anova_res['ss_between']:.1f} / {anova_res['ss_residual']:.1f}")
        a4.metric("Significant Pairs", f"{int(tukey_df['reject'].sum())} / {len(tukey_df)}")

        if anova_res["significant"]:
            st.success(
                f"Statistically significant spatial differences detected for **{PARAMETER_LABELS[anova_param]}** "
                f"(F({anova_res['df_between']}, {anova_res['df_residual']}) = {anova_res['f_stat']:.2f}, "
                f"p = {format_p_value(anova_res['p_value'])} < α = {alpha:.3f})."
            )
        else:
            st.info(
                f"No statistically significant differences across river sections at α = {alpha:.3f} "
                f"(p = {format_p_value(anova_res['p_value'])})."
            )

        t_col1, t_col2 = st.columns([1.15, 1])
        with t_col1:
            plot_tk = tukey_df.copy()
            plot_tk["Status"] = np.where(plot_tk["reject"], "Significant (Reject H₀)", "Not Significant")
            plot_tk["err_plus"] = plot_tk["upper"] - plot_tk["meandiff"]
            plot_tk["err_minus"] = plot_tk["meandiff"] - plot_tk["lower"]

            fig_tukey = go.Figure()
            for status, color in [("Significant (Reject H₀)", "#0284C7"), ("Not Significant", "#94A3B8")]:
                sub_tk = plot_tk[plot_tk["Status"] == status]
                if not sub_tk.empty:
                    fig_tukey.add_trace(
                        go.Scatter(
                            x=sub_tk["meandiff"],
                            y=sub_tk["pair"],
                            mode="markers",
                            name=status,
                            marker=dict(color=color, size=10),
                            error_x=dict(
                                type="data",
                                symmetric=False,
                                array=sub_tk["err_plus"],
                                arrayminus=sub_tk["err_minus"],
                                color=color,
                                thickness=2,
                            ),
                            hovertemplate=(
                                "<b>%{y}</b><br>"
                                "Mean Diff: %{x:.3f}<br>"
                                "<extra></extra>"
                            ),
                        )
                    )
            fig_tukey.add_vline(x=0, line_dash="dash", line_color="#DC2626", line_width=1.5)
            fig_tukey.update_layout(
                **PLOTLY_LAYOUT,
                title=f"Tukey HSD Pairwise Mean Differences ({100 * (1 - alpha):.1f}% Family-Wise CI)",
                xaxis_title="Mean Difference (Group 2 − Group 1)",
                yaxis_title="",
                height=440,
            )
            fig_tukey.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_tukey, width="stretch")

        with t_col2:
            st.markdown("**Tukey HSD Pairwise Table**")
            display_tk = tukey_df[["pair", "meandiff", "p-adj", "lower", "upper", "reject"]].rename(
                columns={
                    "pair": "Comparison",
                    "meandiff": "Mean Diff",
                    "p-adj": "Adj. p-value",
                    "lower": "CI Lower",
                    "upper": "CI Upper",
                    "reject": "Significant",
                }
            )
            st.dataframe(
                display_tk.style.format(
                    {
                        "Mean Diff": "{:.4f}",
                        "Adj. p-value": "{:.4f}",
                        "CI Lower": "{:.4f}",
                        "CI Upper": "{:.4f}",
                    }
                ),
                width="stretch",
                hide_index=True,
                height=400,
            )


# ===========================================================================
# TAB 4: OXYGEN-NITRATE CORRELATIONS
# ===========================================================================
with tab_corr:
    st.subheader("Localized Oxygen vs. Nitrate Correlations by River Section")
    st.caption(
        "Inspects point-by-point linear relationships (Pearson r) inside each river section. "
        "Near-zero local correlations demonstrate that downstream nitrate buildup is driven spatially rather than by local O₂."
    )

    corr_season_options = ["all"] + [s for s in available_seasons if s in set(filtered_df["saison"].astype(str))]
    default_corr_idx = corr_season_options.index("spring") if "spring" in corr_season_options else 0
    selected_corr_season = st.selectbox(
        "Select Season for Section Facets",
        options=corr_season_options,
        index=default_corr_idx,
        format_func=lambda s: "All Selected Seasons Combined" if s == "all" else SEASON_LABELS.get(s, s.title()),
    )

    corr_tbl = compute_section_correlations(filtered_df, season=selected_corr_season)
    plot_corr_df = (
        filtered_df
        if selected_corr_season == "all"
        else filtered_df[filtered_df["saison"].astype(str) == selected_corr_season]
    )

    active_secs = corr_tbl["river_section"].tolist()
    if active_secs:
        fig_facets = make_subplots(
            rows=1,
            cols=len(active_secs),
            shared_yaxes=True,
            subplot_titles=corr_tbl["section_label"].tolist(),
            horizontal_spacing=0.04,
        )
        point_color = SEASON_COLORS.get(SEASON_LABELS.get(selected_corr_season, ""), "#0284C7")

        for idx, sec in enumerate(active_secs, start=1):
            sec_df = plot_corr_df[plot_corr_df["river_section"].astype(str) == sec]
            row_stats = corr_tbl.loc[corr_tbl["river_section"] == sec].iloc[0]

            fig_facets.add_trace(
                go.Scatter(
                    x=sec_df["oxygen_mgL"],
                    y=sec_df["nitrate_mgL"],
                    mode="markers",
                    marker=dict(color=point_color, size=7, opacity=0.72),
                    name=row_stats["section_label"],
                    showlegend=False,
                    hovertemplate="O₂: %{x:.2f} mg/L<br>NO₃: %{y:.2f} mg/L<extra></extra>",
                ),
                row=1,
                col=idx,
            )

            if not np.isnan(row_stats["slope"]) and len(sec_df) > 1:
                x_line = np.linspace(sec_df["oxygen_mgL"].min(), sec_df["oxygen_mgL"].max(), 30)
                y_line = row_stats["slope"] * x_line + row_stats["intercept"]
                fig_facets.add_trace(
                    go.Scatter(
                        x=x_line,
                        y=y_line,
                        mode="lines",
                        line=dict(color="#0F172A", width=2.2),
                        showlegend=False,
                        hoverinfo="skip",
                    ),
                    row=1,
                    col=idx,
                )
                r_text = f"r = {row_stats['pearson_r']:.2f}<br>p = {row_stats['p_value']:.2f}"
            else:
                r_text = "Insufficient data"

            xref = "x domain" if idx == 1 else f"x{idx} domain"
            yref = "y domain" if idx == 1 else f"y{idx} domain"
            fig_facets.add_annotation(
                x=0.96,
                y=0.96,
                xref=xref,
                yref=yref,
                text=r_text,
                showarrow=False,
                align="right",
                bgcolor="rgba(255,255,255,0.88)",
                bordercolor="#CBD5E1",
                borderwidth=1,
                font=dict(size=11, color="#0F172A"),
            )
            fig_facets.update_xaxes(title_text="Oxygen (mg/L)", row=1, col=idx)

        fig_facets.update_yaxes(title_text="Nitrate (mg/L)", row=1, col=1)
        season_title = (
            "All Selected Seasons"
            if selected_corr_season == "all"
            else SEASON_LABELS.get(selected_corr_season, selected_corr_season.title())
        )
        fig_facets.update_layout(
            **PLOTLY_LAYOUT,
            title=f"{season_title}: Oxygen vs. Nitrate Across River Sections",
            height=420,
        )
        st.plotly_chart(fig_facets, width="stretch")

    st.markdown("**Pearson Correlation Summary**")
    corr_display = corr_tbl[["section_label", "n", "pearson_r", "p_value", "slope"]].rename(
        columns={
            "section_label": "River Section",
            "n": "Samples (n)",
            "pearson_r": "Pearson r",
            "p_value": "p-value",
            "slope": "OLS Slope",
        }
    )
    st.dataframe(
        corr_display.style.format({"Pearson r": "{:.4f}", "p-value": "{:.4f}", "OLS Slope": "{:.4f}"}),
        width="stretch",
        hide_index=True,
    )


# ===========================================================================
# TAB 5: OLS INTERACTION MODEL, SIMULATOR & INSIGHTS
# ===========================================================================
with tab_model:
    st.subheader("OLS Interaction Regression Model")
    st.caption("Models Nitrate (mg/L) as a function of Dissolved Oxygen, Season, Oxygen × Season interaction, and River Section.")

    try:
        reg_res = run_interaction_regression(filtered_df, alpha=alpha)
        metrics = reg_res["summary_metrics"]
        coef_df = reg_res["coef_df"]
        diag_df = reg_res["diagnostics_df"]
        ols_model = reg_res["model"]

        st.code(metrics["formula"], language="text")

        r1, r2, r3, r4, r5 = st.columns(5)
        r1.metric("R-squared", f"{metrics['r2']:.3f}")
        r2.metric("Adj. R-squared", f"{metrics['adj_r2']:.3f}")
        r3.metric("F-Statistic", f"{metrics['f_stat']:.1f}", f"p = {format_p_value(metrics['f_pvalue'])}")
        r4.metric("RMSE", f"{metrics['rmse']:.3f} mg/L")
        r5.metric("AIC / BIC", f"{metrics['aic']:.0f} / {metrics['bic']:.0f}")

        st.divider()
        m_left, m_right = st.columns([1.05, 1])

        with m_left:
            coef_plot = coef_df[coef_df["term"] != "Intercept"].copy()
            coef_plot["Status"] = np.where(
                coef_plot["significant"], f"Significant (p < {alpha:.3f})", f"Not Significant (p ≥ {alpha:.3f})"
            )
            coef_plot["err_plus"] = coef_plot["ci_high"] - coef_plot["coef"]
            coef_plot["err_minus"] = coef_plot["coef"] - coef_plot["ci_low"]

            fig_coef = go.Figure()
            for status, color in [
                (f"Significant (p < {alpha:.3f})", "#0284C7"),
                (f"Not Significant (p ≥ {alpha:.3f})", "#94A3B8"),
            ]:
                sub_c = coef_plot[coef_plot["Status"] == status]
                if not sub_c.empty:
                    fig_coef.add_trace(
                        go.Scatter(
                            x=sub_c["coef"],
                            y=sub_c["term"],
                            mode="markers",
                            name=status,
                            marker=dict(color=color, size=9),
                            error_x=dict(
                                type="data",
                                symmetric=False,
                                array=sub_c["err_plus"],
                                arrayminus=sub_c["err_minus"],
                                color=color,
                                thickness=2,
                            ),
                        )
                    )
            fig_coef.add_vline(x=0, line_dash="dash", line_color="#DC2626", line_width=1.5)
            fig_coef.update_layout(
                **PLOTLY_LAYOUT,
                title="Regression Coefficients (95% Confidence Intervals)",
                xaxis_title="Estimated Effect on Nitrate (mg/L)",
                yaxis_title="",
                height=440,
            )
            fig_coef.update_yaxes(autorange="reversed")
            st.plotly_chart(fig_coef, width="stretch")

        with m_right:
            st.markdown("**Model Coefficients Table**")
            st.dataframe(
                coef_df.style.format(
                    {
                        "coef": "{:.4f}",
                        "std_err": "{:.4f}",
                        "t_stat": "{:.3f}",
                        "p_value": "{:.4f}",
                        "ci_low": "{:.4f}",
                        "ci_high": "{:.4f}",
                    }
                ),
                width="stretch",
                hide_index=True,
                height=400,
            )

        d_left, d_right = st.columns(2)
        with d_left:
            diag_df["Season"] = diag_df["saison"].map(lambda s: SEASON_LABELS.get(s, s.title()))
            fig_avp = px.scatter(
                diag_df,
                x="predicted",
                y="actual",
                color="Season",
                opacity=0.72,
                color_discrete_map=SEASON_COLORS,
                title="Model Fit: Actual vs. Predicted Nitrate",
                labels={"predicted": "Predicted Nitrate (mg/L)", "actual": "Actual Nitrate (mg/L)"},
            )
            min_v = float(min(diag_df["actual"].min(), diag_df["predicted"].min()))
            max_v = float(max(diag_df["actual"].max(), diag_df["predicted"].max()))
            fig_avp.add_shape(
                type="line",
                x0=min_v,
                y0=min_v,
                x1=max_v,
                y1=max_v,
                line=dict(color="#0F172A", dash="dash", width=1.8),
            )
            fig_avp.update_layout(**PLOTLY_LAYOUT)
            st.plotly_chart(fig_avp, width="stretch")

        with d_right:
            fig_resid = px.histogram(
                diag_df,
                x="residual",
                nbins=30,
                marginal="box",
                color_discrete_sequence=["#0284C7"],
                title="Residual Distribution (Actual − Predicted)",
                labels={"residual": "Residual (mg/L)"},
            )
            fig_resid.add_vline(x=0, line_dash="dash", line_color="#DC2626", line_width=1.5)
            fig_resid.update_layout(**PLOTLY_LAYOUT, showlegend=False)
            st.plotly_chart(fig_resid, width="stretch")

        # Interactive What-If Nitrate Predictor
        st.divider()
        st.subheader("🔮 What-If Nitrate Concentration Simulator")
        st.caption("Uses the fitted OLS interaction model above to forecast expected nitrate levels.")

        sim_seasons = sorted(filtered_df["saison"].astype(str).unique(), key=lambda s: SEASONS.index(s) if s in SEASONS else 99)
        sim_sections = sorted(
            filtered_df["river_section"].astype(str).unique(),
            key=lambda s: RIVER_SECTIONS.index(s) if s in RIVER_SECTIONS else 99,
        )

        p1, p2, p3, p4 = st.columns([1, 1.2, 1.3, 1.2])
        with p1:
            sim_season = st.selectbox(
                "Season",
                options=sim_seasons,
                format_func=lambda s: SEASON_LABELS.get(s, s.title()),
                key="sim_season",
            )
        with p2:
            sim_section = st.selectbox(
                "River Section",
                options=sim_sections,
                format_func=lambda s: SECTION_LABELS.get(s, s),
                key="sim_section",
            )
        with p3:
            sim_o2 = st.slider(
                "Dissolved Oxygen (mg/L)",
                min_value=float(round(filtered_df["oxygen_mgL"].min(), 1)),
                max_value=float(round(filtered_df["oxygen_mgL"].max(), 1)),
                value=float(round(filtered_df["oxygen_mgL"].mean(), 2)),
                step=0.1,
            )

        pred_input = pd.DataFrame(
            {
                "oxygen_mgL": [sim_o2],
                "saison": [sim_season],
                "river_section": [sim_section],
            }
        )
        pred_summary = ols_model.get_prediction(pred_input).summary_frame(alpha=0.05)
        pred_mean = float(pred_summary["mean"].iloc[0])
        ci_lo = float(pred_summary["mean_ci_lower"].iloc[0])
        ci_hi = float(pred_summary["mean_ci_upper"].iloc[0])

        with p4:
            st.metric(
                "Predicted Nitrate",
                f"{pred_mean:.2f} mg/L",
                f"95% Mean CI: [{ci_lo:.2f}, {ci_hi:.2f}]",
            )

    except ValueError as err:
        st.warning(str(err))

    st.divider()
    st.subheader("Executive Insights & Watershed Recommendations")

    ic1, ic2 = st.columns(2)
    with ic1:
        st.markdown(
            """
            <div class="insight-card">
                <h4>🌊 Intense Downstream Nitrate Accumulation</h4>
                <p>
                    Nitrate concentrations rise consistently and substantially from the headwaters (<strong>A1</strong>)
                    to the river mouth (<strong>A5</strong>). In the full dataset, ANOVA confirms highly significant spatial
                    variation (p ≈ 4.25 × 10⁻¹⁷⁴) and Tukey HSD shows every single pairwise section difference is significant.
                </p>
            </div>
            <div class="insight-card">
                <h4>🗓️ Seasonal Shifts (Spring vs. Autumn & Beyond)</h4>
                <p>
                    Seasonal dynamics strongly shape water chemistry: both Nitrate (Mann-Whitney U, p &lt; 0.001) and
                    Dissolved Oxygen (Two-sample T-test, p = 0.0654 at α = 0.075) differ significantly between Spring and Autumn,
                    with Summer showing the lowest oxygen and highest nitrate levels overall.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ic2:
        st.markdown(
            """
            <div class="insight-card">
                <h4>🔗 Weak Local O₂–NO₃ Coupling</h4>
                <p>
                    Within individual river sections, Pearson correlation coefficients (r) between Oxygen and Nitrate
                    stay close to zero across seasons. Point-by-point oxygen fluctuations do not locally drive nitrate levels.
                </p>
            </div>
            <div class="insight-card">
                <h4>🧭 Management Implication</h4>
                <p>
                    Because nitrate accumulates cumulatively along the river continuum (OLS R² = 0.758 across season and section),
                    remediation should prioritize <strong>watershed-wide agricultural runoff and wastewater controls</strong>
                    upstream rather than isolated single-section interventions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
