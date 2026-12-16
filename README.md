# Financial Performance & Abnormal Sales Analysis

**Tools:** Python, Pandas, NumPy, Statsmodels, Matplotlib  
**Project type:** Financial statement analysis | Academic portfolio project

## Overview

This project analyzes firm-level financial statement data to estimate expected sales performance and identify deviations from an ordinary least squares (OLS) benchmark. It extends an MGT153 abnormal-sales exercise with industry-year benchmarking, robust statistical inference, model comparison, and regression diagnostics.

The analysis focuses on three questions:

- Which financial characteristics are associated with scaled sales?
- How does sales performance relative to the model benchmark vary across industries?
- How sensitive are the results to alternative model specifications and standard error estimators?

## Dataset and Sample

The supplied financial dataset covers 2012–2017. The analysis retains the latest dated record per firm-calendar-year, constructs consecutive-year lagged variables, filters invalid observations, and excludes rows with missing regression inputs after selected imputations.

| Metric | Result |
|---|---:|
| Raw observations | 45,070 |
| Prepared observations | 16,048 |
| Regression observations | 14,367 |
| Firms in regression sample | 4,420 |
| Two-digit SIC industries in regression sample | 69 |

The original dataset is not included in this repository.

## Methodology

1. **Data cleaning:** Validate required columns, handle missing values, remove duplicate firm-year records, and filter invalid financial observations.
2. **Feature engineering:** Construct lagged financial variables, year-over-year changes, asset-scaled measures, and book-to-market ratios. Current sales are divided by current assets; prior sales and the other asset-scaled predictors use prior-year assets.
3. **Regression analysis:** Estimate scaled sales using OLS and compare conventional, HC3 heteroskedasticity-robust, and industry-clustered standard errors.
4. **Abnormal sales:** Calculate the difference between actual and fitted scaled sales. Positive residuals indicate sales above the model benchmark; negative residuals indicate sales below it.
5. **Industry analysis:** Summarize abnormal sales by two-digit SIC industry and year.
6. **Model diagnostics:** Evaluate correlations, variance inflation factors (VIF), Cook's distance, and alternative regression specifications.

## Key Findings

- The baseline model achieved an in-sample R² of **0.8082** and an adjusted R² of **0.8080**.
- Prior scaled sales had a positive coefficient of **0.7285**, with p < 0.001 under all three standard error estimators.
- Statistical inference was sensitive to the choice of standard errors. For example, the employee-level variable was significant under conventional OLS (p = 0.0017), but not under HC3 (p = 0.7250) or industry-clustered inference (p = 0.3176).
- The baseline model exhibited severe multicollinearity, with a maximum VIF of **10,458.61** for the receivables-change variable.

### Actual vs. Predicted Sales

![Actual versus predicted scaled sales](outputs/figures/actual_vs_predicted.png)

The fitted values provide an in-sample benchmark for evaluating scaled sales. They are not forecasts of future sales.

### Correlation Analysis

![Correlation heatmap](outputs/figures/correlation_heatmap.png)

Strong correlations between several financial level and change variables motivated a comparison of alternative regression specifications.

## Model Comparison

Three OLS specifications were estimated using the same 14,367 observations. All retain prior scaled sales and book-to-market. The baseline includes both financial levels and changes, while the alternatives retain either levels or changes.

| Metric | Baseline | Level | Change |
|---|---:|---:|---:|
| Predictors | 12 | 7 | 7 |
| R² | 0.8082 | 0.7998 | 0.7902 |
| Adjusted R² | 0.8080 | 0.7997 | 0.7901 |
| Maximum VIF | 10,458.61 | 45.29 | 35.73 |
| Mean VIF | 2,028.88 | 11.69 | 10.16 |
| AIC | 11,898.57 | 12,507.09 | 13,175.83 |
| BIC | 11,997.01 | 12,567.68 | 13,236.41 |

The level model reduced maximum VIF by **99.57%** while maintaining an in-sample R² of approximately 0.80. Both alternative specifications substantially reduced multicollinearity, although some VIF values remained high. The baseline retained the highest in-sample fit and lowest AIC and BIC.

The alternative models are used for sensitivity analysis. The reported abnormal-sales measures are calculated from the baseline model.

[Full model comparison results](outputs/tables/model_comparison.csv)

## Industry Analysis

![Mean abnormal sales by industry](outputs/figures/industry_abnormal_sales.png)

Industry-level summaries compare average baseline residuals across the ten industries with the largest regression sample sizes. The results highlight differences relative to the model benchmark rather than differences in profitability or future sales growth.

## Project Structure

```text
financial-performance-abnormal-sales-analysis/
├── data/
│   └── README.md
├── notebooks/
│   └── README.md
├── outputs/
│   ├── figures/
│   └── tables/
├── src/
│   ├── __init__.py
│   └── analysis.py
├── .gitignore
├── README.md
├── requirements.txt
└── run_analysis.py
```

The repository includes eight figures and twelve analysis output files, covering missing values, descriptive statistics, regression results, industry-year summaries, model comparison, and regression diagnostics.

## How to Run

Python 3.10+ is recommended. From the repository root, install the required packages:

```bash
pip install -r requirements.txt
```

Place an authorized copy of `Financials.csv` in the `data/` directory, then run:

```bash
python run_analysis.py
```

The script generates tables and figures in `outputs/`. The original dataset and the row-level firm-year output are excluded from Git tracking. An authorized dataset is required to reproduce the analysis.

## Limitations

- The latest record per calendar year is used as the annual observation; fiscal-year alignment may differ.
- Selected missing values are imputed using overall or industry means. Lagged variables are constructed before imputation, so missing prior-period inputs can still affect sample selection.
- The regression sample retains approximately 31.88% of the original rows, which may limit representativeness.
- Multicollinearity remains a concern, even in the reduced specifications.
- Cook's distance identifies potentially influential observations; flagged cases are not automatically removed.
- Industry-year benchmarks are calculated within the regression sample and include the firms being evaluated.
- The analysis is observational and in-sample. Residuals depend on model specification and do not establish causality, misconduct, or future predictive performance.

## Future Improvements

- Examine the relationship between abnormal sales and subsequent sales growth.
- Test sensitivity to alternative missing-value treatments and influential observations.
- Evaluate model performance on held-out periods.

## Author and Acknowledgments

**Irene Hsueh**

Developed as an extension of an MGT153 course exercise. AI-assisted tools were used during development and documentation. The source dataset is not redistributed; course materials and derived outputs remain subject to applicable permissions.
