# River Water Quality Analysis 🌊📊

An exploratory and statistical analysis of dissolved oxygen (`oxygen_mgL`) and nitrate (`nitrate_mgL`) concentrations across five river sections (`A1_headwaters` to `A5_mouth`) and two seasons (`spring` and `autumn`).

## Dataset

- **`waterquality.csv`**: 900 water quality observations (semicolon-separated) containing:
  - `ID`: Sample identifier
  - `river_section`: Spatial zones (`A1_headwaters`, `A2_upper_course`, `A3_middle_course`, `A4_lower_course`, `A5_mouth`)
  - `saison`: Sampling season (`spring`, `autumn`)
  - `nitrate_mgL`: Nitrate concentration (mg/L)
  - `oxygen_mgL`: Dissolved oxygen concentration (mg/L)

## Analysis Workflow (`RiverDataset.ipynb`)

1. **Data Cleaning & Descriptive Statistics**: Cleans raw CSV formatting and computes overall and grouped (`saison` × `river_section`) mean, min, and max values.
2. **Seasonal Hypothesis Testing (`alpha = 0.075`)**: Evaluates normality (Shapiro-Wilk) and variance homogeneity (Levene's test) to compare Spring vs. Autumn distributions via Two-sample T-test or Mann-Whitney U test.
3. **Spatial Analysis (ANOVA & Post-hoc)**: Runs one-way ANOVA and Tukey's HSD pairwise comparisons across all five river sections.
4. **Visualization & Correlation Analysis**: Box plots by season/section and 1×5 faceted regression scatter plots with Pearson `r` annotations for Spring and Autumn.
5. **Interaction Regression Model**: Fits an OLS model (`nitrate_mgL ~ oxygen_mgL * C(saison) + C(river_section)`) to examine combined spatial, seasonal, and oxygen effects on nitrate levels.

## Key Findings

- **Strong Downstream Nitrate Accumulation**: Nitrate levels increase significantly from headwaters (`A1`) to the mouth (`A5`), with all pairwise section comparisons statistically significant (Tukey HSD).
- **Seasonal Differences**: Both nitrate (`p < 0.001`) and oxygen (`p = 0.0654`, significant at `alpha = 0.075`) show seasonal shifts between Spring and Autumn.
- **Weak Local Oxygen–Nitrate Correlation**: Within individual sections in both seasons, Pearson correlation coefficients (`r`) remain close to zero, indicating broader spatial and seasonal drivers rather than point-by-point coupling.

## Tech Stack

- Python (`streamlit`, `plotly`, `pandas`, `numpy`, `scipy`, `statsmodels`)

## Run the Streamlit Dashboard

```bash
pip install -r requirements.txt
streamlit run app.py
```

The interactive dashboard (`app.py` + `analysis.py`) includes:
- Global season, river section, significance level (`α`), and custom CSV upload controls
- Downstream spatial profiles, distribution explorers (box/violin), and Season × Section heatmaps
- Automated Spring/Autumn (or any 2-season) Shapiro-Wilk, Levene, T-test / Mann-Whitney U hypothesis testing
- One-way ANOVA & Tukey HSD confidence interval forest plots
- Faceted O₂ vs. NO₃ correlation plots and OLS interaction model + What-If nitrate simulator
