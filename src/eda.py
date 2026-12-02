import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt 
import seaborn as sns 
from src.config import OUTPUT_DIR, TARGET 

def run_eda(df):
    out = OUTPUT_DIR /"eda"
    out.mkdir(parents = True , exist_ok = True)
    sns.set_theme(style = "whitegrid")
    
    #Target distribution : skewness help decide wheather
    #transformation is worth testing
    fig, ax = plt.subplots(figsize = (8,5))
    sns.histplot(df[TARGET], kde = True, ax = ax)
    fig.tight_layout()
    fig.savefig(out / "target_distribution.png", dpi = 150)
    plt.close(fig)
    
    #Numeric correlations are exploratory, not proof of causation.
    fig, ax = plt.subplots(figsize = (8,6))
    sns.heatmap(df.select_dtypes('number').corr(), annot=True, cmap = "coolwarm",
                center = 0, fmt = ".2f", ax = ax)
    
    ax.set_title("Numeric feature correlation")
    fig.tight_layout()
    fig.savefig(out / "correlation_heatmap.png", dpi = 150)
    plt.close(fig)
    
    for feature in ['age','bmi','children']:
        fig, ax = plt.subplots(figsize = (7,5))
        sns.scatterplot(data = df, x = feature, y = TARGET, alpha = 0.65, ax = ax)
        sns.regplot(data = df, x = feature, y = TARGET, scatter = False, color = 'red', ax = ax)
        
        ax.set_title(f"{feature} vs insurance charges")
        fig.tight_layout()
        fig.savefig(out / f"{feature}_vs_charges.png", dpi = 150)
        plt.close(fig)
        
    fig, ax = plt.subplots(figsize = (7,5))
    sns.boxplot(data = df, x = "smoker", y = TARGET, ax = ax)
    ax.set_title("Insurance charges by smoking status")
    fig.tight_layout()
    fig.savefig(out / "charges_by_smoker.png", dpi = 150)
    plt.close(fig)
    
    summary = df.describe(include = 'all').transpose()
    summary.to_csv(out /"descriptive_summary.csv")
    df.isna().sum().rename("missing_count").to_csv(out /"missing_values.csv")
    print(f"EDA output saved to :{out}")
        
    