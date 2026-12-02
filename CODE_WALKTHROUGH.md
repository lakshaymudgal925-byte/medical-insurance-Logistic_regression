# Code walkthrough: from raw data to deployed regression model

This guide explains what each project file does, why each step exists, and how the pieces connect.

## 1. `src/config.py` — one place for project settings

The configuration file stores the project root, data location, target column, feature names, test fraction, and random seed.

Why this matters:
- Avoids repeating file paths and column names throughout the code.
- Makes experiments easier to reproduce.
- Reduces errors caused by inconsistent feature lists.

`ROOT_DIR` is computed relative to the file itself, so commands work when launched from the repository root.

## 2. `src/data_loader.py` — validate before analysis

`load_data()` reads the CSV and checks that every expected column exists.

This is a small but important production habit: fail early with a useful message instead of allowing a later model error that is harder to diagnose.

The loader returns a copy containing only the expected project columns. It does not silently invent missing fields.

## 3. `src/eda.py` — understand the data before modeling

The EDA script creates:
- A histogram and density curve for `charges`.
- A numeric correlation heatmap.
- Scatterplots of age, BMI, and children against charges.
- A boxplot comparing charges by smoker status.
- Descriptive statistics and missing-value counts.

Interpretation:
- A right-skewed target means a small number of observations have very high charges.
- A visible trend in a scatterplot can motivate a feature, but does not prove causation.
- Correlation measures linear association between numeric columns. It does not detect every nonlinear relationship.
- Boxplots help compare distributions and identify potential extreme values.

The EDA figures are saved rather than displayed interactively, which makes the script suitable for repeatable runs and automated environments.

## 4. `src/preprocessing.py` — transformations belong inside a pipeline

The numeric branch:
1. Fills missing numeric values with the training median.
2. Standardizes numeric values using the training mean and standard deviation.

The categorical branch:
1. Fills missing categories with the most frequent training category.
2. One-hot encodes categories.
3. Drops the first category per variable to avoid redundant dummy columns when an intercept is present.

Why scale?
Ridge penalizes coefficient magnitude. Without scaling, a feature measured in large units can be penalized differently from a feature measured in small units. Standardization puts numeric predictors on comparable scales.

Why a pipeline?
During cross-validation, each fold must learn its own imputation values, scaling parameters, and categories from that fold's training portion. A pipeline makes this happen correctly and prevents preprocessing leakage.

## 5. `src/train.py` — train and compare models

### A. Separate predictors and target

`X` contains the six input columns. `y` contains `charges`.

### B. Hold out test data

`train_test_split()` creates training and test partitions. The test data is not used to fit preprocessing or tune alpha.

### C. Fit OLS

`LinearRegression()` is the ordinary least-squares baseline. It minimizes the sum of squared residuals.

### D. Tune Ridge

Ridge uses an L2 penalty. `GridSearchCV` tries candidate alpha values with five-fold cross-validation on the training data. The scoring value is negative RMSE because Scikit-learn follows a convention where larger scores are better.

The chosen estimator is refit on all training data by GridSearchCV.

### E. Evaluate once on the test set

Both OLS and Ridge are scored on the same held-out test rows. This is a fair comparison of their predictive performance on that split.

### F. Save the artifact

The saved joblib file contains the entire fitted pipeline, including the fitted preprocessing and regression estimator. The app can therefore accept raw input columns and apply exactly the same transformations used during training.

## 6. `src/diagnostics.py` — check model behavior

### VIF

Variance Inflation Factor measures how well one transformed predictor can be explained by the remaining predictors. Large values suggest multicollinearity.

VIF is computed on the transformed training design matrix, not the test data. The residual-assumption plots and tests are calculated for the OLS baseline, since those classical assumptions are most directly tied to OLS inference. Ridge remains the cross-validation-selected predictive model. The one-hot encoding reference categories are dropped to avoid the exact dummy-variable trap.

VIF is a diagnostic, not an instruction to delete every feature with a high score. Ridge can stabilize predictions under correlated predictors, but it does not make the underlying variables independent.

### Residuals vs fitted

A good-looking plot has residuals scattered around zero without a strong curve or funnel. Curvature can indicate a missing nonlinear pattern. A funnel can suggest non-constant error variance.

### Q-Q plot

Points near the reference line suggest residuals are approximately normal. Large deviations, especially in the tails, suggest departures from normality.

Normal residuals are especially relevant for classical small-sample inference, not a strict requirement for making useful predictions.

### Breusch-Pagan test

The test evaluates whether residual variance is associated with fitted values / explanatory variables. A small p-value is evidence against constant variance, not proof of a specific cause.

### Shapiro-Wilk test

This test evaluates normality. It is highly sensitive in larger samples, so interpret it with the Q-Q plot rather than as a pass/fail gate.

## 7. `app.py` — interactive prediction interface

Streamlit builds a browser-based UI from Python:
- Sidebar controls collect age, sex, BMI, children, smoker status, and region.
- A Pandas DataFrame formats the user input with the exact feature names expected by the pipeline.
- The fitted pipeline predicts the charge estimate.
- Model metadata displays the selected model and training CV RMSE.

The app does not retrain the model when a user changes a slider. It loads the saved artifact once with `st.cache_resource`.

The prediction is an estimate based on historical training data, not a guaranteed quote.

## 8. `requirements.txt` — reproducible environment

This file lists the external Python libraries needed by the project. Install them with:

```bash
pip install -r requirements.txt
```

For a fully frozen production environment, generate a lock file with exact versions after testing on your deployment platform.

## 9. `README.md` — how another person runs the project

The README is the project's entry point. It explains the problem, setup, data source, commands, methodology, outputs, limitations, and possible extensions.

## 10. Recommended learning sequence

1. Read the dataset and run the EDA script.
2. Inspect every generated plot and write observations.
3. Read `preprocessing.py` and explain why transformations are inside the pipeline.
4. Run `train.py` and compare OLS with Ridge.
5. Inspect test metrics, VIF, residual plots, and diagnostic tests.
6. Run the Streamlit app and test multiple realistic inputs.
7. Try a different train/test seed and see how much metrics vary.

## 11. Important statistical note: prediction versus inference

This project is primarily designed for learning predictive modeling. Ridge is useful for prediction when predictors are correlated, but its coefficients are shrunk and should not be interpreted like ordinary least-squares coefficients.

If the goal changes to statistical inference, use a clearly specified OLS model and examine assumptions, uncertainty intervals, influential observations, and model specification. Do not treat a low p-value as proof of causality.
