import json 
import numpy as np 
import pandas as pd 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import statsmodels.api as sm
from scipy.stats import shapiro 
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from src.config import OUTPUT_DIR

def transformed_design_matrix(preprocessor, X_train):
    """Transform training predictors using the already-fitted preprocessor."""
    matrix = preprocessor.transform(X_train)
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    names = preprocessor.get_feature_names_out()
    return pd.DataFrame(matrix, columns = names, index = X_train.index)

def calculate_vif(design):
    """Calculate VIF on transformed training predictors (no intercept column)."""
    rows = []
    for i, name in enumerate(design.columns):
        try:
            vif = variance_inflation_factor(design.to_numpy(dtype = float), i)
        except Exception:
            vif = np.inf
        rows.append({"feature": name, "VIF": float(vif)})
    return pd.DataFrame(rows).sort_values("VIF", ascending= False)

def run_diagnostics(model, X_train, y_train, y_pred_train):
    out = OUTPUT_DIR / "diagnostics"
    out.mkdir(parents = True, exist_ok = True)
    
    prep =  model.named_steps["preprocessor"]
    design = transformed_design_matrix(prep, X_train)
    vif = calculate_vif(design)
    vif.to_csv(out / "vif.csv", index = False)
    
    residuals = np.array(y_train) - np.asarray(y_pred_train)
    fitted = np.asarray(y_pred_train)
    
    # Residuals vs fitted: look for curvature or changing spread.
    fig, ax = plt.subplots(figsize = (7,6))
    ax.scatter(fitted, residuals, alpha = 0.6)
    ax.axhline(0, linestyle = "--", color = "red")
    ax.set_xlabel("Fitted values")
    ax.set_ylabel("Residuals")
    ax.set_title("Residuals vs Fitted values")
    fig.tight_layout()
    fig.savefig(out /"residuals_vs_fitted.png", dpi = 150)
    plt.close(fig)
    
    # Q-Q plot: assess whether residuals are approximately normal.
    fig  = sm.qqplot(residuals, line = "45", fit = True)
    plt.title("Residuals Q-Q plot")
    plt.tight_layout()
    plt.savefig(out /"residual__qq.png", dpi = 150)
    plt.close()
    
    #Breusch Pagan test: small p- value suggests non-constant alongside the error variance.q-q   plot.
    exop = sm.add_constant(fitted)
    bp_lm, bp_lm_p,bp_f, bp_f_p = het_breuschpagan(residuals, exop)
    
    #Shapiro wilk is senstive for lorge sample sizes, so we will use a random sample of 5000 residuals to test for normality.
    sample = residuals if len(residuals) <= 5000 else residuals[:5000]
    shapiro_stat, shapiro_p = shapiro(sample)
    
    result = {
        "breusch_pagan": float(bp_lm),
        "breusch_pagan_p_value": float(bp_lm_p),
        "shapiro_statistic" : float(shapiro_stat),
        "shapiro_p_value": float(shapiro_p),
        "condition_number_transformed_X": float(np.linalg.cond(design.to_numpy()))
        
    }  
    
    with open(out / "diagnostic_test.json", "w") as f:
        json.dump(result, f, indent = 2)
    return vif, result
        