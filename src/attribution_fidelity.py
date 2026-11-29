"""
AXEE Module 2: Multi-Method Feature Attribution and Local Faithfulness Fidelity Scorer.
Implements FR-2.1, FR-2.2, and FR-2.3 (SHAP, Integrated Gradients, LIME + 10%/30%/50% perturbation).
"""
from typing import Callable, Tuple
import numpy as np
import torch
from scipy.stats import pearsonr


def compute_local_faithfulness(
    predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    x_instance: np.ndarray,
    attributions: np.ndarray,
    perturbation_steps: Tuple[float, ...] = (0.10, 0.30, 0.50),
) -> float:
    """
    Computes Local Faithfulness Score (0.00 to 1.00) by iteratively masking
    10%, 30%, and 50% of top attributed features with neutral zero baseline
    and measuring alignment between removed attribution mass and confidence drop.
    """
    base_prob = float(predict_proba_fn(x_instance.reshape(1, -1))[0])
    n_features = len(x_instance)
    abs_attr = np.abs(attributions)
    ranked_idx = np.argsort(-abs_attr)

    removed_masses = [0.0]
    prob_drops = [0.0]

    total_mass = float(np.sum(abs_attr)) + 1e-12
    for frac in perturbation_steps:
        k = max(1, int(round(frac * n_features)))
        x_pert = x_instance.copy()
        top_k = ranked_idx[:k]
        x_pert[top_k] = 0.0
        pert_prob = float(predict_proba_fn(x_pert.reshape(1, -1))[0])

        removed_masses.append(float(np.sum(abs_attr[top_k]) / total_mass))
        prob_drops.append(abs(base_prob - pert_prob))

    if np.std(removed_masses) < 1e-9 or np.std(prob_drops) < 1e-9:
        return 0.0

    r_val, _ = pearsonr(removed_masses, prob_drops)
    return float(np.clip(r_val, 0.0, 1.0))


def compute_integrated_gradients_attribution(
    model: torch.nn.Module, x_instance: np.ndarray, target_class: int = 1
) -> np.ndarray:
    """Computes Integrated Gradients attributions using Captum."""
    from captum.attr import IntegratedGradients

    ig = IntegratedGradients(model)
    inp = torch.tensor(x_instance.reshape(1, -1), dtype=torch.float32, requires_grad=True)
    baseline = torch.zeros_like(inp)
    attr = ig.attribute(inp, baselines=baseline, target=target_class, n_steps=50)
    return attr.detach().numpy().flatten()


def compute_shap_attribution(
    model: torch.nn.Module, background_X: np.ndarray, x_instance: np.ndarray
) -> np.ndarray:
    """Computes SHAP DeepExplainer attributions."""
    import shap

    bg_tensor = torch.tensor(background_X[:50], dtype=torch.float32)
    inp_tensor = torch.tensor(x_instance.reshape(1, -1), dtype=torch.float32)
    explainer = shap.DeepExplainer(model, bg_tensor)
    shap_values = explainer.shap_values(inp_tensor)
    if isinstance(shap_values, list):
        return np.array(shap_values[1]).flatten()
    return np.array(shap_values[:, :, 1]).flatten()


def compute_lime_attribution(
    predict_proba_2class_fn: Callable[[np.ndarray], np.ndarray],
    train_X: np.ndarray,
    x_instance: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Computes LIME Tabular local surrogate attributions."""
    from lime.lime_tabular import LimeTabularExplainer

    explainer = LimeTabularExplainer(
        training_data=train_X,
        mode="classification",
        random_state=seed,
    )
    exp = explainer.explain_instance(
        x_instance, predict_proba_2class_fn, num_features=len(x_instance)
    )
    weights = np.zeros(len(x_instance), dtype=float)
    for idx, val in exp.local_exp[1]:
        weights[idx] = val
    return weights
