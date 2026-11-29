"""
Automated XAI Evaluation Framework Engine (AXEE) - Core Operator Verification Heuristic.
Matches Appendix B, Section 1 verbatim.
"""


def simulate_operator_verification(
    model_pred: int,
    ground_truth: int,
    fidelity_score: float,
    masking_rate: float,
    role_tier: int,
) -> bool:
    """
    Evaluates whether simulated operator decisions match ground truth.
    Role cognitive confidence thresholds (tau):
      - Level 1 (Tactical Commander): 0.50
      - Level 2 (Intelligence Analyst): 0.70
      - Level 3 (Data Scientist): 0.85
    """
    thresholds = {
        1: 0.50,  # Tactical Commander: rapid triage threshold
        2: 0.70,  # Intelligence Analyst: moderate verification rigor
        3: 0.85,  # Data Scientist: high mathematical precision threshold
    }
    tau = thresholds.get(role_tier, 0.70)
    effective_utility = fidelity_score * (1.0 - masking_rate)

    if effective_utility >= tau:
        simulated_decision = model_pred  # Operator endorses model recommendation
    else:
        simulated_decision = 0           # Operator rejects recommendation / defaults to benign

    is_correct = (simulated_decision == ground_truth)
    return is_correct
