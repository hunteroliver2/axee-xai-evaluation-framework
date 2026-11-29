.headers on
.mode column
SELECT COUNT(*) AS total_logged_trials FROM experiment_results;
SELECT trial_id, dataset, method, fidelity_x1, role_tier, masking_x3,
       effective_util, task_f1_y, is_correct
FROM experiment_results
LIMIT 10;
