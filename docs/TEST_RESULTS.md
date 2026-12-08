# Executed validation — 8 December 2026
Local environment: Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5.
Training: 6,000 synthetic data rows; 3,600 train / 1,200 validation / 1,200 test.
Candidate validation PR AUC: logistic regression 0.6771, random forest 0.6694, hist gradient boosting 0.6594.
Selected logistic regression, threshold 0.30. Held-out ROC AUC 0.7920, PR AUC 0.7065, precision 0.5489, recall 0.7512, F1 0.6343.
Confusion matrix (TN, FP / FN, TP): [[511,263],[106,320]].
Quality gate passed.
Two integration test methods passed: local end-to-end workflow includes ready/model endpoints, bounded prediction, invalid input, retrieval relevance, abstention, drift, metrics, authentication; mocked semantic embedding + LLM path validates API response shape and citation retrieval.
Synthetic metrics do not establish real-world forecasting or production readiness.
Docker engine unavailable in validation environment. Docker/Kubernetes/Azure, MLflow and FAISS templates not executed. Real external LLM API not called.

Local live HTTP benchmark, 100 predictions with 4 threads (not an SLA):
{'requests': 100, 'failures': 0, 'successful_rps': 899.9, 'p50_ms': 3.7, 'p95_ms': 9.11}
