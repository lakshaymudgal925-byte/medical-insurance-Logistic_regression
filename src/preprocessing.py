from sklearn.compose import ColumnTransformer 
from sklearn.impute import SimpleImputer 
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import   OneHotEncoder, StandardScaler
from src.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES

def build_preprocessor():
    """Create trian-fitted transformation for numberic and categorical data."""
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy = "median")),
        ('scaler', StandardScaler()),
    ])
    
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy = "most_frequent")),
        ("encoder", OneHotEncoder(drop = "first", handle_unknown = "ignore")),
        
    ])
    
    return ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        
    ])