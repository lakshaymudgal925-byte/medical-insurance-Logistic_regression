# EDA guide

Run `python -m src.train` from the project root to generate the plots under `outputs/eda/`.

Use this checklist while interpreting the figures:

1. Target distribution: Is `charges` skewed? Are there extreme high values?
2. Age: Is the association approximately linear, or does it bend?
3. BMI: Does the relationship look weak, strong, or different across groups?
4. Smoking: Compare medians, spread, and outliers between groups.
5. Correlation: Which numeric predictors are linearly associated?
6. Missingness: Are any fields incomplete?
7. Data quality: Are ages, BMI values, children counts, and categories plausible?

Write findings in your own words. EDA is not complete merely because plots have been generated.
