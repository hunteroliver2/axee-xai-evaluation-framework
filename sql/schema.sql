-- AXEE v1.0.4 SQLite Relational Schema
CREATE TABLE IF NOT EXISTS experiment_results (
    trial_id INTEGER PRIMARY KEY,
    dataset TEXT NOT NULL CHECK (dataset IN ('CICIDS2017', 'UNSW-NB15')),
    method TEXT NOT NULL CHECK (method IN ('SHAP', 'IG', 'LIME')),
    fidelity_x1 REAL NOT NULL CHECK (fidelity_x1 >= 0.0 AND fidelity_x1 <= 1.0),
    role_tier INTEGER NOT NULL CHECK (role_tier IN (1, 2, 3)),
    masking_x3 REAL NOT NULL CHECK (masking_x3 IN (0.00, 0.25, 0.50, 0.75)),
    effective_util REAL NOT NULL,
    task_f1_y REAL NOT NULL CHECK (task_f1_y >= 0.0 AND task_f1_y <= 1.0),
    is_correct INTEGER NOT NULL CHECK (is_correct IN (0, 1))
);
