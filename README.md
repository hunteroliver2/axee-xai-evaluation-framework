# Automated XAI Evaluation Framework Engine (AXEE)

**Doctoral Dissertation Software Artifact**  
**Title:** *Evaluating Explainable Artificial Intelligence for Explanation-Supported Verification Accuracy in High-Stakes Defense and Federal Operations*  
**Author:** Hunter Oliver  
**Institution:** Department of Doctoral Studies, Colorado Technical University  
**Version:** 1.0.4  

---

## Overview

The **Automated XAI Evaluation Framework Engine (AXEE)** is a modular, Python-based Design Science Research (DSR) software artifact engineered to quantitatively evaluate post hoc explainable artificial intelligence (XAI) methods under defense-relevant operational role constraints and multi-level security compartmentation.

AXEE unifies four sequential architectural modules:
1. **Module 1 — Ingestion & Baseline Inference Engine (`src/preprocessing.py`, `src/baseline_mlp.py`):** Ingests high-dimensional network telemetry (CICIDS2017 and UNSW-NB15), executes z-score standardization, one-hot encoding, and identifier sanitization, and trains a 3-hidden-layer Multi-Layer Perceptron (`128 -> 64 -> 32 -> Softmax(2)`) subject to a mandatory unmasked quality gate (`Task F1 >= 0.90`).
2. **Module 2 — Multi-Method Feature Attribution & Fidelity Scorer (`src/attribution_fidelity.py`):** Computes local post hoc feature attributions via **SHAP**, **Integrated Gradients (Captum)**, and **LIME**, and measures mathematical faithfulness via 10%, 30%, and 50% input perturbation routines (Local Faithfulness Score, `0.00` to `1.00`).
3. **Module 3 — Dynamic Granularity Adaptation Module (`src/granularity_masking.py`):** Adapts raw attributions into three operational cognitive role tiers:
   - **Level 1 (Tactical Commander, `tau = 0.50`):** Top 3 risk factors abstracted into categorical risk indicators.
   - **Level 2 (Intelligence Analyst, `tau = 0.70`):** Top 10 ranked features with directional class contribution indicators.
   - **Level 3 (Data Scientist, `tau = 0.85`):** Unconstrained full-dimensional attribution weights and raw gradient tensors.
4. **Module 4 — Security-Constrained Classification Masking Layer (`src/granularity_masking.py`):** Enforces deterministic zero-baseline feature redaction across four quartilic compartmentation levels (`0.00`, `0.25`, `0.50`, `0.75`) prioritized in descending order of feature importance.

---

## Repository Structure

```text
axee-xai-evaluation-framework/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── SHA256SUMS.txt
├── run_axee_pipeline.py
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── baseline_mlp.py
│   ├── attribution_fidelity.py
│   ├── granularity_masking.py
│   ├── verification_heuristic.py
│   └── statistical_analysis.py
├── sql/
│   ├── schema.sql
│   └── verify_db.sql
├── data/
│   └── README.md
└── outputs/
    ├── axee_telemetry_archive_final.db
    ├── experiment_results.csv
    ├── axee_execution_log.txt
    └── sample_outputs/
        ├── example1_commander_brief.txt
        ├── example2_analyst_report.txt
        ├── example3_data_scientist_table.csv
        └── example4_security_masked_comparison.csv
```

---

## Environment Setup

AXEE was validated on **Ubuntu 22.04.4 LTS** (8-Core CPU @ 3.20 GHz, 16 GB RAM) using **Python 3.11.8** with locked global random seed `42`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Running the Pipeline

### Option A: Run with Benchmarked Datasets (CICIDS2017 & UNSW-NB15)
Place the official CSV files in `data/raw/` (see `data/README.md`) and execute:

```bash
python run_axee_pipeline.py --data-dir data/raw --seed 42
```

### Option B: Run Self-Contained Verification Mode (No Raw CSV Download Required)
To inspect the full end-to-end execution, SQLite logging, and OLS statistical analysis on synthetic telemetry matching the 80-feature and 49-feature dimensional schemas:

```bash
python run_axee_pipeline.py --demo --seed 42
```

### Verify Archived SQLite Database (`outputs/axee_telemetry_archive_final.db`)

```bash
sqlite3 outputs/axee_telemetry_archive_final.db < sql/verify_db.sql
```

### Verify File Integrity (SHA-256)

```bash
sha256sum -c SHA256SUMS.txt
```

---

## Citation

> Oliver, H. (2026). *Evaluating explainable artificial intelligence for explanation-supported verification accuracy in high-stakes defense and federal operations* [Doctoral dissertation, Colorado Technical University].
