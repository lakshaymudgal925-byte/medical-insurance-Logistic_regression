# Medical Insurance Cost Prediction
## Multiple Linear Regression and Ridge Regression

An end-to-end, educational regression project that estimates individual medical insurance charges from demographic and lifestyle variables. It compares Ordinary Least Squares (OLS) with Ridge Regression, evaluates multicollinearity, performs residual diagnostics, and serves predictions through Streamlit.

> **Important:** This is a learning demonstration, not an insurance quote, medical assessment, or financial recommendation. The dataset is historical and may not represent current prices or every population.

## 1. Problem statement

Given age, sex, BMI, number of children, smoking status, and US region, estimate the `charges` field.

- **Target:** `charges` (continuous)
- **Predictors:** `age`, `sex`, `bmi`, `children`, `smoker`, `region`
- **Dataset:** Medical Cost Personal Dataset, commonly distributed as `insurance.csv`
- **Source:** https://www.kaggle.com/datasets/mirichoi0218/insurance

## 2. Project structure

```text
medical-insurance-regression/
├── data/insurance.csv
├── notebooks/EDA_GUIDE.md
├── outputs/
│   ├── eda/
│   ├── diagnostics/
│   └── metrics/
├── artifacts/
│   ├── best_model.joblib
│   └── model_metadata.json
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   ├── diagnostics.py
│   └── train.py
├── app.py
├── requirements.txt
├── README.md
└── CODE_WALKTHROUGH.md
```

Generated folders and model artifacts are created when the training script runs.

## 3. Setup

### Windows (PowerShell)

```powershell
git clone <your-repository-url>
cd medical-insurance-regression
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### macOS / Linux

```bash
git clone <your-repository-url>
cd medical-insurance-regression
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 4. Add the dataset

Download `insurance.csv` from the Kaggle dataset page above. Put it here:

```text
data/insurance.csv
```

The expected columns are:

```text
age, sex, bmi, children, smoker, region, charges
```

The project does not redistribute the dataset. Check the dataset page for its license and terms.

## 5. Run the project

Run commands from the repository root.

### Generate EDA, train models, evaluate and save artifacts

```bash
python -m src.train
```

This command:
1. Validates and loads the dataset.
2. Saves EDA plots and descriptive summaries.
3. Creates a train/test split.
4. Fits an OLS pipeline.
5. Tunes Ridge alpha with five-fold cross-validation on training data.
6. Evaluates both models on the held-out test set.
7. Computes VIF and residual diagnostics for the selected model.
8. Saves the fitted pipeline and metadata.

### Launch the Streamlit app

```bash
streamlit run app.py
```

Train the model before launching the app.

## 6. Methodology

### Train/test split

An 80/20 split is used. The test set is held back until final evaluation. Preprocessing is fitted inside each model pipeline, so imputation, scaling, and category encoding are learned from training data only.

### Preprocessing

- Numeric variables: median imputation and standardization.
- Categorical variables: most-frequent imputation and one-hot encoding.
- `drop='first'` avoids redundant dummy columns for each categorical feature when an intercept is included.
- `handle_unknown='ignore'` makes inference robust to an unseen category.

### OLS

Ordinary Least Squares estimates coefficients by minimizing the sum of squared residuals. It is an interpretable baseline, but correlated predictors can make coefficient estimates unstable.

### Ridge Regression

Ridge adds an L2 penalty to the squared-error objective. The penalty shrinks coefficients and can reduce variance when predictors are correlated.

The penalty strength `alpha` is selected from `[0.01, 0.1, 1, 10, 100, 1000]` using five-fold cross-validation on training data. The held-out test set is not used for hyperparameter selection.

## 7. Evaluation

The project reports:

- **R²:** proportion of target variation explained on the evaluated sample.
- **Adjusted R²:** adjusts R² for the number of predictors; interpret cautiously when using encoded features.
- **MAE:** average absolute prediction error, in charge units.
- **MSE:** average squared prediction error.
- **RMSE:** square root of MSE, in charge units.

Do not assume a model is good from R² alone. Compare error magnitudes, inspect residual plots, and assess whether assumptions are plausible.

## 8. Multicollinearity and diagnostics

VIF is calculated on the transformed training predictors. As a rough guide, high VIF values (often 5 or 10, depending on context) can indicate problematic linear dependence. Thresholds are heuristics, not automatic rules. One-hot encoding and dummy-variable choices also affect interpretation.

The project saves:
- `outputs/diagnostics/vif.csv`
- `outputs/diagnostics/residuals_vs_fitted.png`
- `outputs/diagnostics/residual_qq.png`
- `outputs/diagnostics/diagnostic_tests.json`

The Breusch-Pagan test checks for evidence of non-constant residual variance. The Shapiro-Wilk test checks residual normality but is sensitive to sample size. Use plots and subject-matter reasoning alongside p-values.

The condition number is a scale-sensitive diagnostic; interpret it in the context of the standardized design matrix.

## 9. Output files

| Path | Contents |
|---|---|
| `outputs/eda/` | EDA figures, summaries, missingness |
| `outputs/metrics/test_metrics.csv` | OLS and Ridge test metrics |
| `outputs/diagnostics/` | VIF, residual plots and diagnostic tests |
| `artifacts/best_model.joblib` | Fitted preprocessing + Ridge model |
| `artifacts/model_metadata.json` | Model configuration and metrics |

## 10. Limitations and responsible use

- The dataset is relatively small and represents a particular US insurance context.
- Observational relationships do not establish causation.
- The target can be strongly skewed and may contain influential observations.
- A single random split gives one estimate of generalization performance.
- Fairness, privacy, data representativeness, and regulatory requirements matter for real insurance applications.
- Never use this educational model to set real premiums or make decisions about individuals.

## 11. Suggested extensions

1. Compare log-transformed target modeling and retransformation effects.
2. Add interaction terms such as smoker × BMI, with cross-validation.
3. Compare Lasso and Elastic Net.
4. Use repeated cross-validation for more stable performance estimates.
5. Add permutation importance and coefficient confidence intervals.
6. Add automated tests and a reproducible experiment log.

## 12. Troubleshooting

**FileNotFoundError:** Ensure the CSV is named exactly `insurance.csv` and is inside `data/`.

**ModuleNotFoundError: src:** Run commands from the repository root and use `python -m src.train`, not `python src/train.py`.

**App says model is missing:** Run `python -m src.train` successfully before `streamlit run app.py`.

**Different results:** Check package versions, dataset version, and random seed.
