# Model card — incident likelihood classifier
Owner: portfolio project maintainer. Status: synthetic-data lab, not approved for production.
Intended use: demonstrate ML engineering lifecycle using simulated IT metrics. Advisory decision support only; no automatic operational action.
Not intended for: identifying real root cause, employee monitoring, high-stakes decisions, or enforcing changes.
Training data: seeded simulated metric rows, six numeric inputs, Bernoulli incident outcome from a synthetic scoring rule. No personal or production data.
Evaluation: 60/20/20 sequential split of simulated rows; candidate selection via validation PR AUC, threshold maximizing validation F1, held-out test metrics in EXAMPLE_EVALUATION.json. Real deployment must use temporal splits and validate incident forecast horizon, calibration, class imbalance, asset and site subgroups.
Safety: validate inputs, monitor feature shift, record checksum and source data hash, authenticate API, use only trusted model binaries. Maintain approval and rollback record.
Uncertainty: probability is a fitted estimate for simulated distribution, not validated risk for live systems. False alarms and missed incidents remain possible.
Approval checklist before production: source permissions, labeling quality, subgroup evaluation, error-cost threshold, shadow evaluation, penetration test, change control, data retention and incident runbook.
