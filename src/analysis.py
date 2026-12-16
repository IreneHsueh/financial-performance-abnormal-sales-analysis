from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "Financials.csv"
OUT = ROOT / "outputs"
TABLES = OUT / "tables"
FIGURES = OUT / "figures"

PREDICTORS = [ "Scaled_prevSales", "Scaled_Emp","Scaled_EmpChange", "Scaled_COGS",
    "Scaled_COGSChange","Scaled_Rec","Scaled_RecChange","Scaled_XOPR",
    "Scaled_XOPRChange","Scaled_AP","Scaled_APChange","BookToMarket" ]

FORMULA = "Scaled_Sales ~ " + " + ".join(PREDICTORS)

REQUIRED = [ "gvkey", "datadate", "2_digit_sic", "SALE", "AT", 
            "EMP", "COGS", "REC", "XOPR", "AP", "BV", "MV"]

def save_figure(fig, filename):
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=300)
    plt.close(fig)

def analyze_missing_values(raw):

    missing = pd.DataFrame({
        "missing_count": raw.isnull().sum(),
        "missing_pct": raw.isnull().mean() * 100})

    missing = missing.sort_values("missing_pct")

    missing.to_csv(TABLES / "missing_values_by_column.csv")

    fig, ax = plt.subplots(figsize=(10, 6))

    missing["missing_pct"].plot(kind="barh", ax=ax)
    ax.set_title("Missing Values by Financial Variable")
    ax.set_xlabel("Missing Values (%)")
    ax.set_ylabel("Financial Variable")
    save_figure(fig, "missing_values.png")


# ==================================================
# Data Cleaning and Feature Engineering
# ==================================================

def prepare_data(raw):

    # Validate required columns
    missing = sorted(set(REQUIRED) - set(raw.columns))

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = raw.copy()

    # Convert dates
    df["datadate"] = pd.to_datetime(
        df["datadate"].astype(str),
        format="%Y%m%d",
        errors="coerce"
    )

    df = df.dropna(subset=["gvkey", "datadate"]).copy()

    df["Year"] = df["datadate"].dt.year

    # Convert financial variables to numeric
    for c in ["SALE", "AT", "EMP", "COGS", "REC",
              "XOPR", "AP", "BV", "MV"]:

        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Keep the latest observation per firm-calendar-year
    df = df.sort_values(["gvkey", "datadate"]).drop_duplicates(
        ["gvkey", "Year"], keep="last"
    ).copy()

    # Create lagged variables
    lag_cols = ["SALE", "AT", "EMP", "COGS",
                "REC", "XOPR", "AP"]

    for c in lag_cols:
        df["prev" + c] = df.groupby("gvkey")[c].shift(1)

    prior_year = df.groupby("gvkey")["Year"].shift(1)

    valid_lag = df["Year"].sub(prior_year).eq(1)

    # Handle missing values
    for c in ["AP", "REC", "BV"]:
        df[c] = df[c].fillna(df[c].mean())

    df["MV"] = df["MV"].fillna(
        df.groupby("2_digit_sic")["MV"].transform("mean")
    )

    # Remove invalid observations
    df = df[
        (df.XOPR > 0) &
        (df.COGS > 0) &
        (df.BV >= 0) &
        (df.SALE >= 0) &
        (df.AT > 0) &
        (df.prevAT > 0) &
        valid_lag
    ].copy()

    # Scale financial variables
    df["Scaled_Sales"] = df.SALE / df.AT

    df["Scaled_prevSales"] = df.prevSALE / df.prevAT

    for source, label in [
        ("EMP", "Emp"),
        ("COGS", "COGS"),
        ("REC", "Rec"),
        ("XOPR", "XOPR"),
        ("AP", "AP")
    ]:

        df[f"Scaled_{label}"] = df[source] / df.prevAT

        df[f"Scaled_{label}Change"] = (
            df[source] - df["prev" + source]
        ) / df.prevAT

    # Book-to-market ratio
    df["BookToMarket"] = df.BV / df.MV.where(df.MV != 0)

    return df.replace([np.inf, -np.inf], np.nan)


# ==================================================
# Regression Analysis
# ==================================================

def run_regression(prepared):

    sample = prepared.dropna(
        subset=["Scaled_Sales"] + PREDICTORS + ["2_digit_sic"]
    ).copy()

    # Ordinary Least Squares
    model = smf.ols(FORMULA, data=sample).fit()

    # Robust standard errors
    hc3 = model.get_robustcov_results(cov_type="HC3")

    # Industry-clustered standard errors
    cluster = model.get_robustcov_results(
        cov_type="cluster",
        groups=sample["2_digit_sic"]
    )

    # Compare regression results
    comparison = pd.DataFrame({
        "OLS_coefficient": model.params,
        "OLS_standard_error": model.bse,
        "OLS_p_value": model.pvalues,
        "HC3_standard_error": hc3.bse,
        "HC3_p_value": hc3.pvalues,
        "Industry_cluster_standard_error": cluster.bse,
        "Industry_cluster_p_value": cluster.pvalues
    })

    comparison.to_csv(TABLES / "regression_comparison.csv")

    # Export regression summaries
    (TABLES / "ols_summary.txt").write_text(
        model.summary().as_text()
    )

    (TABLES / "hc3_summary.txt").write_text(
        hc3.summary().as_text()
    )

    (TABLES / "industry_clustered_summary.txt").write_text(
        cluster.summary().as_text()
    )

    # Model fit statistics
    model_stats = pd.DataFrame({
        "Observations": [int(model.nobs)],
        "Unique_Firms": [sample.gvkey.nunique()],
        "Industries": [sample["2_digit_sic"].nunique()],
        "R_squared": [model.rsquared],
        "Adjusted_R_squared": [model.rsquared_adj]
    })

    model_stats.to_csv(
        TABLES / "model_fit_statistics.csv",
        index=False
    )

    return sample, model


# ==================================================
# Abnormal Sales Analysis
# ==================================================

def calculate_abnormal_sales(sample, model):

    result = sample.copy()

    result["predicted_scaled_sales"] = model.fittedvalues

    result["abnormal_sales_scaled"] = model.resid

    return result


# ==================================================
# Industry Benchmarking
# ==================================================

def analyze_industries(result):

    result["industry_year_mean_sales"] = (
        result.groupby(["2_digit_sic", "Year"])
        ["SALE"].transform("mean")
    )

    result["industry_to_company_sales_ratio"] = (
        result.industry_year_mean_sales /
        result.SALE.replace(0, np.nan)
    )

    # Industry-year summary
    industry_year = result.groupby(
        ["2_digit_sic", "Year"]
    ).agg(
        firm_years=("gvkey", "size"),
        mean_abnormal_sales=("abnormal_sales_scaled", "mean"),
        median_abnormal_sales=("abnormal_sales_scaled", "median")
    ).reset_index()

    industry_year.to_csv(
        TABLES / "industry_year_summary.csv",
        index=False
    )

    # Compare the 10 largest industries by sample size
    industry = result.groupby("2_digit_sic").agg(
        firm_years=("gvkey", "size"),
        mean_abnormal_sales=("abnormal_sales_scaled", "mean")
    )

    industry = industry.sort_values(
        "firm_years", ascending=False
    ).head(10)

    industry = industry.sort_values("mean_abnormal_sales")

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(
        industry.index.astype(str),
        industry["mean_abnormal_sales"]
    )
    ax.axvline(0, linestyle="--")
    ax.set_title("Mean Abnormal Sales by Industry")
    ax.set_xlabel("Mean Abnormal Scaled Sales")
    ax.set_ylabel("2-Digit SIC Industry")
    save_figure(fig, "industry_abnormal_sales.png")

    return result


# ==================================================
# Multicollinearity Analysis
# ==================================================

def check_multicollinearity(sample):

    x = sm.add_constant(
        sample[PREDICTORS].astype(float)
    )

    vif = pd.DataFrame({
        "Variable": x.columns,
        "VIF": [
            variance_inflation_factor(x.values, i)
            for i in range(x.shape[1])
        ]
    })

    vif = vif[vif.Variable != "const"]

    vif = vif.sort_values("VIF", ascending=False)

    vif.to_csv(TABLES / "vif.csv", index=False)

    return vif


# ==================================================
# Model Comparison
# ==================================================

def compare_models(sample):

    level_predictors = [
        "Scaled_prevSales",
        "Scaled_Emp",
        "Scaled_COGS",
        "Scaled_Rec",
        "Scaled_XOPR",
        "Scaled_AP",
        "BookToMarket"
    ]

    change_predictors = [
        "Scaled_prevSales",
        "Scaled_EmpChange",
        "Scaled_COGSChange",
        "Scaled_RecChange",
        "Scaled_XOPRChange",
        "Scaled_APChange",
        "BookToMarket"
    ]

    model_specs = {
        "Baseline Model": PREDICTORS,
        "Level Model": level_predictors,
        "Change Model": change_predictors
    }

    results = []

    for name, predictors in model_specs.items():

        formula = "Scaled_Sales ~ " + " + ".join(predictors)

        model = smf.ols(formula, data=sample).fit()

        x = sm.add_constant(sample[predictors].astype(float))

        vif_values = [
            variance_inflation_factor(x.values, i)
            for i in range(1, x.shape[1])
        ]

        results.append({
            "Model": name,
            "Variables": len(predictors),
            "Observations": int(model.nobs),
            "R_squared": model.rsquared,
            "Adjusted_R_squared": model.rsquared_adj,
            "Max_VIF": max(vif_values),
            "Mean_VIF": np.mean(vif_values),
            "AIC": model.aic,
            "BIC": model.bic
        })

    comparison = pd.DataFrame(results)

    comparison.to_csv(
        TABLES / "model_comparison.csv",
        index=False
    )

    print("\n========== Model Comparison ==========")
    print(comparison.round(4).to_string(index=False))

    return comparison


# ==================================================
# Correlation Analysis
# ==================================================

def analyze_correlations(sample):

    correlation = sample[PREDICTORS].corr()

    correlation.to_csv(
        TABLES / "correlation_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(12, 10))

    heatmap = ax.imshow(
        correlation,
        cmap="coolwarm",
        vmin=-1,
        vmax=1
    )
    ax.set_xticks(range(len(PREDICTORS)))
    ax.set_yticks(range(len(PREDICTORS)))
    ax.set_xticklabels(
        PREDICTORS,
        rotation=90
    )
    ax.set_yticklabels(PREDICTORS)

    for i in range(len(PREDICTORS)):
        for j in range(len(PREDICTORS)):

            ax.text(
                j, i,
                f"{correlation.iloc[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8
            )

    fig.colorbar(heatmap, ax=ax)
    ax.set_title("Financial Variables Correlation Matrix")
    save_figure(fig, "correlation_heatmap.png")

    return correlation


# ==================================================
# Influential Observation Analysis
# ==================================================

def analyze_influential_observations(result, model):

    result["cooks_distance"] = (
        model.get_influence().cooks_distance[0]
    )

    threshold = 4 / len(result)

    result["above_cooks_4_over_n"] = (
        result.cooks_distance > threshold
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(
        range(len(result)),
        result.cooks_distance,
        s=5,
        alpha=0.4
    )
    ax.axhline(threshold, color="red", linestyle="--")
    ax.set_title("Cook's Distance")
    ax.set_xlabel("Observation")
    ax.set_ylabel("Cook's Distance")
    save_figure(fig, "cooks_distance.png")

    return result


# ==================================================
# Descriptive Statistics
# ==================================================

def descriptive_analysis(sample):

    sample[["SALE", "AT", "EMP", "COGS", "REC",
            "XOPR", "AP", "BV", "MV"]].describe().to_csv(
        TABLES / "descriptive_statistics.csv"
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(sample.SALE, bins=40)
    ax.set_title("Sales Distribution")
    ax.set_xlabel("Sales")
    ax.set_ylabel("Firm-Year Count")
    save_figure(fig, "sales_distribution.png")


# ==================================================
# Regression Visualizations
# ==================================================

def plot_regression_results(result):

    # Actual vs Predicted Sales
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        result.predicted_scaled_sales,
        result.Scaled_Sales,
        s=8,
        alpha=0.2
    )

    lo = min(
        result.predicted_scaled_sales.min(),
        result.Scaled_Sales.min()
    )

    hi = max(
        result.predicted_scaled_sales.max(),
        result.Scaled_Sales.max()
    )
    ax.plot([lo, hi], [lo, hi], "--")
    ax.set_title("Actual vs Predicted Scaled Sales")
    ax.set_xlabel("Predicted Scaled Sales")
    ax.set_ylabel("Actual Scaled Sales")
    save_figure(fig, "actual_vs_predicted.png")

    # Residuals vs Predicted Sales
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        result.predicted_scaled_sales,
        result.abnormal_sales_scaled,
        s=8,
        alpha=0.2
    )
    ax.axhline(0, linestyle="--")
    ax.set_title("Abnormal Sales vs Predicted Sales")
    ax.set_xlabel("Predicted Scaled Sales")
    ax.set_ylabel("Abnormal Scaled Sales")
    save_figure(fig, "abnormal_sales_vs_predicted.png")

    # Abnormal Sales Distribution
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.hist(result.abnormal_sales_scaled.dropna(), bins=40)
    ax.set_title("Abnormal Sales Distribution")
    ax.set_xlabel("Abnormal Scaled Sales")
    ax.set_ylabel("Firm-Year Count")
    save_figure(fig, "abnormal_sales_distribution.png")


# ==================================================
# Main Analysis Pipeline
# ==================================================

def main():

    # Load data
    if not DATA.exists():
        raise FileNotFoundError(f"Missing file: {DATA}")

    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(DATA)

    # Data quality assessment
    analyze_missing_values(raw)

    # Data cleaning and feature engineering
    prepared = prepare_data(raw)

    # Regression analysis
    sample, model = run_regression(prepared)

    # Descriptive statistics
    descriptive_analysis(sample)

    # Abnormal sales
    result = calculate_abnormal_sales(sample, model)

    # Industry benchmarking
    result = analyze_industries(result)

    # Regression diagnostics
    vif = check_multicollinearity(sample)

    compare_models(sample)

    analyze_correlations(sample)

    result = analyze_influential_observations(result, model)

    # Visualizations
    plot_regression_results(result)

    # Sample construction
    pd.DataFrame({
        "Step": [
            "Raw observations",
            "Prepared observations",
            "Regression observations"
        ],
        "Observations": [
            len(raw),
            len(prepared),
            len(sample)
        ]
    }).to_csv(
        TABLES / "sample_construction.csv",
        index=False
    )

    # Export local results
    result.to_csv(
        TABLES / "firm_year_abnormal_sales_LOCAL_ONLY.csv",
        index=False
    )

    # Display key results
    print("\n========== Analysis Complete ==========")

    print(f"Raw observations: {len(raw):,}")
    print(f"Regression observations: {len(sample):,}")
    print(f"Unique firms: {sample.gvkey.nunique():,}")
    print(f"R-squared: {model.rsquared:.4f}")
    print(f"Adjusted R-squared: {model.rsquared_adj:.4f}")

    print("\n========== VIF Results ==========")
    print(vif.round(2))

    print("\nAll tables and figures have been saved.")


if __name__ == "__main__":
    main()
