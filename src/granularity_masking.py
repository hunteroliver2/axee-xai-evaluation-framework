"""
AXEE Modules 3 & 4: Dynamic Granularity Adaptation & Security-Constrained Classification Masking.
Implements FR-3.1 and FR-4.1 through FR-4.3.
"""
from typing import Dict, List, Any, Tuple
import numpy as np


MASKING_QUARTILES = (0.00, 0.25, 0.50, 0.75)


def apply_security_masking(
    x_instance: np.ndarray,
    attributions: np.ndarray,
    masking_rate: float,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Module 4: Replaces the top M proportion of features (ranked by descending
    baseline attribution importance) with a neutral baseline of 0.0.
    """
    x_masked = x_instance.copy()
    attr_masked = attributions.copy()
    n_features = len(x_instance)
    n_redact = int(round(masking_rate * n_features))

    if n_redact <= 0:
        return x_masked, attr_masked, []

    ranked_idx = np.argsort(-np.abs(attributions))
    redacted_indices = ranked_idx[:n_redact].tolist()
    x_masked[redacted_indices] = 0.0
    attr_masked[redacted_indices] = 0.0
    return x_masked, attr_masked, redacted_indices


def adapt_cognitive_granularity(
    feature_names: List[str],
    attributions: np.ndarray,
    role_tier: int,
) -> Dict[str, Any]:
    """
    Module 3: Transforms raw attribution vectors into role-calibrated representations.
      - Level 1 (Tactical Commander): Top 3 features, categorical risk labels.
      - Level 2 (Intelligence Analyst): Top 10 features, directional indicators.
      - Level 3 (Data Scientist): Full-dimensional numerical feature weight vector.
    """
    ranked_idx = np.argsort(-np.abs(attributions))

    if role_tier == 1:
        top3 = []
        for idx in ranked_idx[:3]:
            mag = abs(attributions[idx])
            risk_label = "High Risk" if mag >= 0.15 else ("Moderate Risk" if mag >= 0.05 else "Low Risk")
            top3.append({"feature": feature_names[idx], "risk_level": risk_label})
        return {"role_tier": 1, "role_name": "Tactical Commander", "top_factors": top3}

    if role_tier == 2:
        top10 = []
        for rank, idx in enumerate(ranked_idx[:10], start=1):
            val = float(attributions[idx])
            direction = "+" if val >= 0 else "-"
            impact = "Strong" if abs(val) >= 0.15 else ("Moderate" if abs(val) >= 0.05 else "Slight")
            polarity = "Hostile" if val >= 0 else "Benign"
            top10.append({
                "rank": rank,
                "feature": feature_names[idx],
                "direction": direction,
                "impact": f"{impact} {polarity}",
            })
        return {"role_tier": 2, "role_name": "Intelligence Analyst", "ranked_features": top10}

    return {
        "role_tier": 3,
        "role_name": "Data Scientist",
        "full_attributions": {
            feature_names[i]: float(attributions[i]) for i in range(len(feature_names))
        },
    }
