# Financial Performance & Abnormal Sales Analysis

**Tools:** Python, Pandas, NumPy, StatsModels, Matplotlib  
**Project type:** Financial statement analysis / academic portfolio project

## Overview
This project analyzes firm-level financial statement data to study sales performance relative to an OLS benchmark. It extends an MGT153 abnormal-sales exercise with industry-year benchmarking, robust inference, and regression diagnostics.

**Research question:** Which firm financial characteristics are associated with sales above or below the model's predicted level, and how sensitive are the findings to robust standard errors and industry context?

## Dataset and sample
The supplied dataset contains **45,070 rows**, **9,172 unique firms**, and **69 two-digit SIC industries**. Dates range from **2012-11-30** to **2017-10-31**.

The data contains repeated `gvkey`-calendar-year records. The analysis retains the latest dated record per firm-calendar-year, creating **40,095 annual observations**. **30,910** rows have a valid consecutive-calendar-year lag. The final complete-case regression sample contains **14,367 observations** from **4,420 firms**.

## Methodology
The dependent variable is `Scaled_Sales` (SALE / current AT). Predictors are scaled by prior-year AT: prior sales; employee level/change; COGS level/change; receivables level/change; operating expenses (XOPR) level/change; accounts payable level/change; and book-to-market.

The analysis mirrors the course script's imputation choices: AP, REC, and BV use overall means; MV uses the mean within two-digit SIC industry. Other missing model inputs are excluded. Raw EMP and COGS values are preserved before scaling, avoiding the original script's transformations before lagged changes are calculated.

**Abnormal sales** is the OLS residual: actual scaled sales minus predicted scaled sales. Positive values are above the model benchmark; negative values are below it. This is model-relative, not causal evidence or evidence of misconduct.

## Results from the supplied dataset
| Metric | Result |
|---|---:|
| Regression observations | 14,367 |
| Firms in regression sample | 4,420 |
| Industry groups | 69 |
| R-squared | 0.8082 |
| Adjusted R-squared | 0.8080 |

### Initial findings
1. Prior sales is a stable positive correlate: `Scaled_prevSales` coefficient = 0.7285, with p < 0.001 under OLS, HC3, and industry-clustered inference.
2. Inference method matters: `Scaled_Emp` is significant under conventional OLS (p = 0.001708) but not under HC3 (p = 0.725).
3. Multicollinearity is severe: the largest VIF is 8345.0 for `Scaled_RecChange`. Coefficient interpretations need caution; review the overlapping level/change predictors.
4. 297 observations exceed the conventional Cook's distance screening threshold of 4/n. These are flagged for review, not automatically deleted.

These are associations in an observational dataset, not causal effects.

## Diagnostics and outputs
The project compares conventional OLS, HC3 robust standard errors, and standard errors clustered by two-digit SIC. It also creates actual-versus-predicted, residual, abnormal-sales distribution, VIF, Cook's distance, and industry-year summary outputs.

## How to run
1. Install Python 3.10+ and dependencies: `pip install -r requirements.txt`
2. Place an authorized `Financials.csv` in `data/`.
3. Run `python run_analysis.py` from the repository root.

The script writes tables and figures to `outputs/`. A row-level firm-year output is generated locally; review data permissions before sharing it.

## Limitations
- Keeping the latest dated record per calendar year is an explicit annualization choice; revisit if fiscal-year rather than calendar-year reporting is intended.
- Mean imputation can distort relationships and does not account for imputation uncertainty.
- Very high VIF indicates severe multicollinearity.
- Cook's distance flags influential cases; it does not prove data errors.
- Abnormal sales depends on model specification.
- The original CSV is not included. Confirm redistribution permissions before publishing source data.

## Author
Add your name and project date.
