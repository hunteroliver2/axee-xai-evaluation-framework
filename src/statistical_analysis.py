"""
AXEE Phase 6: Inferential OLS Multiple Linear Regression, Assumption Checks,
Multicollinearity (VIF), Interaction Testing, and Cross-Dataset Diagnostics.
"""
from typing import Dict, Any
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from scipy.stats import shapiro


def run_inferential_ols(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Fits Equation 1:
      Y = B0 + B1(X1: Fidelity) + B2(D1: Commander) + B3(D2: Analyst) + B4(X3: Masking) + e
    Reference category for Cognitive Granularity is Level 3 (Data Scientist).
    """
    work = df.copy()
    work["D1_commander"] = (work["role_tier"] == 1).astype(float)
    work["D2_analyst"] = (work["role_tier"] == 2).astype(float)

    X = sm.add_constant(work[["fidelity_x1", "D1_commander", "D2_analyst", "masking_x3"]])
    y = work["task_f1_y"]

    model = sm.OLS(y, X).fit()

    # Variance Inflation Factors (VIF)
    vifs = {
        col: float(variance_inflation_factor(X.values, i))
        for i, col in enumerate(X.columns)
        if col != "const"
    }

    # Classical OLS assumptions
    shapiro_w, shapiro_p = shapiro(model.resid)
    bp_stat, bp_p, _, _ = het_breuschpagan(model.resid, X)

    # Interaction model (X1 * X3)
    work["X1_X3_interaction"] = work["fidelity_x1"] * work["masking_x3"]
    X_int = sm.add_constant(
        work[["fidelity_x1", "D1_commander", "D2_analyst", "masking_x3", "X1_X3_interaction"]]
    )
    int_model = sm.OLS(y, X_int).fit()

    return {
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "f_stat": float(model.fvalue),
        "f_pvalue": float(model.f_pvalue),
        "params": model.params.to_dict(),
        "bse": model.bse.to_dict(),
        "tvalues": model.tvalues.to_dict(),
        "pvalues": model.pvalues.to_dict(),
        "vifs": vifs,
        "shapiro_w": float(shapiro_w),
        "shapiro_p": float(shapiro_p),
        "bp_chi2": float(bp_stat),
        "bp_p": float(bp_p),
        "interaction_coef": float(int_model.params["X1_X3_interaction"]),
        "interaction_p": float(int_model.pvalues["X1_X3_interaction"]),
    }
