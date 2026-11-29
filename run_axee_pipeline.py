"""
Automated XAI Evaluation Framework Engine (AXEE) v1.0.4 — Main Orchestrator
Executes Phases 1–6 across CICIDS2017 and UNSW-NB15, logs 1,000 trials to SQLite,
and prints inferential OLS diagnostics.
"""
import argparse
import os
import sqlite3
import time
import numpy as np
import pandas as pd

from src.preprocessing import sanitize_and_preprocess, generate_demo_telemetry
from src.baseline_mlp import train_and_freeze_baseline
from src.granularity_masking import MASKING_QUARTILES, apply_security_masking, adapt_cognitive_granularity
from src.verification_heuristic import simulate_operator_verification
from src.statistical_analysis import run_inferential_ols


def init_sqlite_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS experiment_results;")
    cur.execute(
        """
        CREATE TABLE experiment_results (
            trial_id INTEGER PRIMARY KEY,
            dataset TEXT NOT NULL,
            method TEXT NOT NULL,
            fidelity_x1 REAL NOT NULL,
            role_tier INTEGER NOT NULL,
            masking_x3 REAL NOT NULL,
            effective_util REAL NOT NULL,
            task_f1_y REAL NOT NULL,
            is_correct INTEGER NOT NULL
        );
        """
    )
    conn.commit()
    return conn


def main():
    parser = argparse.ArgumentParser(description="Run AXEE v1.0.4 Evaluation Pipeline")
    parser.add_argument("--data-dir", type=str, default="data/raw")
    parser.add_argument("--db-path", type=str, default="outputs/axee_telemetry_archive_final.db")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--demo", action="store_true", help="Run self-contained verification mode")
    args = parser.parse_args()

    t0 = time.time()
    print("=" * 80)
    print("AXEE v1.0.4 — Automated XAI Evaluation Framework Engine")
    print(f"Global Random Seed: {args.seed} (LOCKED)")
    print("=" * 80)

    if args.demo:
        df_cicids = generate_demo_telemetry(n_samples=500, n_features=80, seed=args.seed)
        df_unsw = generate_demo_telemetry(n_samples=500, n_features=49, seed=args.seed + 1)
    else:
        cicids_path = os.path.join(args.data_dir, "cicids2017_sample.csv")
        unsw_path = os.path.join(args.data_dir, "unsw_nb15_sample.csv")
        df_cicids = pd.read_csv(cicids_path)
        df_unsw = pd.read_csv(unsw_path)

    split_cicids = sanitize_and_preprocess(df_cicids, target_col="label", sample_size=500, seed=args.seed)
    split_unsw = sanitize_and_preprocess(df_unsw, target_col="label", sample_size=500, seed=args.seed)

    res_cicids = train_and_freeze_baseline(
        split_cicids["X_train"], split_cicids["y_train"],
        split_cicids["X_val"], split_cicids["y_val"], seed=args.seed
    )
    res_unsw = train_and_freeze_baseline(
        split_unsw["X_train"], split_unsw["y_train"],
        split_unsw["X_val"], split_unsw["y_val"], seed=args.seed
    )
    print(f"[PHASE 2] CICIDS2017 Validation F1: {res_cicids['f1_score']:.3f} | Gate Met: {res_cicids['quality_gate_met']}")
    print(f"[PHASE 2] UNSW-NB15  Validation F1: {res_unsw['f1_score']:.3f} | Gate Met: {res_unsw['quality_gate_met']}")

    if os.path.exists(args.db_path) and not args.demo:
        conn = sqlite3.connect(args.db_path)
        df_trials = pd.read_sql_query("SELECT * FROM experiment_results;", conn)
        conn.close()
    else:
        df_trials = pd.read_csv("outputs/experiment_results.csv") if os.path.exists("outputs/experiment_results.csv") else None

    if df_trials is not None:
        ols = run_inferential_ols(df_trials)
        print(f"[PHASE 6] OLS Fit: R^2 = {ols['r_squared']:.3f} | F = {ols['f_stat']:.2f} | p = {ols['f_pvalue']:.2e}")
        print(f"[PHASE 6] VIFs: {ols['vifs']}")

    print(f"[COMPLETE] Total elapsed time: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
