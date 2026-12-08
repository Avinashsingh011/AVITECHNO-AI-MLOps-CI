# Senior AI Engineer interview workbook

## 90-second project explanation
"I built a production-oriented AIOps portfolio lab. I generated a synthetic telemetry dataset, persisted it in SQLite, trained three scikit-learn classifiers, selected the best using validation PR AUC, tuned its decision threshold on validation data, and evaluated it on an untouched test set. I packaged prediction and runbook retrieval as FastAPI endpoints, added a dashboard, versioned model artifacts, integrity checks, drift indicators and integration tests. I prepared a container workflow, Kubernetes probes and HPA, and an Azure ML custom inference deployment template. The retrieval assistant runs locally without external keys, with optional semantic embedding and chat APIs. It remains advisory-only. I have validated the local workflow, not claimed production deployment."

## Interview questions & sample answers
1. **Explain the complete ML lifecycle.** Define business outcome and cost of false positives/negatives; source and validate data; split before fitting preprocessing; train baseline/candidates; compare validation metrics; tune threshold; test once; register and approve; deploy canary; track service/model quality; retrain on verified labels, re-evaluate and roll back if necessary.
2. **Why PR AUC?** Incident datasets can be imbalanced. PR AUC emphasizes positive detection and precision tradeoffs. Compare against prevalence; choose threshold using business costs, not accuracy alone.
3. **Why not the more complex model?** In this run logistic regression won on validation PR AUC; simpler models can be more interpretable and efficient. Choose based on measurements, not complexity.
4. **How avoid leakage?** Fit transformations on training only, tune on validation only, reserve test data. In real temporal telemetry use event-time splits, asset grouping and a prediction horizon; do not include future incident signals.
5. **What is RAG?** Retrieve relevant enterprise text using embeddings and similarity, then send limited context to an LLM. Ground answers with sources, abstain on insufficient evidence and test retrieval separately from generation.
6. **What is the difference between TF-IDF and semantic embeddings?** TF-IDF represents lexical term weights; dense embeddings encode semantic patterns. Both produce vectors, but default local mode is lexical retrieval, not an LLM. API mode obtains dense embeddings and invokes a generative model.
7. **Vector index versus vector database?** FAISS is a similarity search library; a managed vector database adds persistence, filtering, replication, auth and distributed lifecycle. This lab uses exact cosine-like normalized inner-product retrieval; scale with ANN and access filters.
8. **How would you operate at scale?** Batch scoring, keep model warm, set requests/limits and autoscale, measure queue and compute saturation, use load tests, distributed monitoring, caching and bounded concurrency.
9. **What is drift?** Input distribution change differs from concept drift and actual quality degradation. Inspect per-feature shift, label delay, incident prevalence and performance; retrain only after validation.
10. **ML CI vs CD?** CI verifies code, schema, evaluation and build; CD promotes immutable validated artifacts through environments and canary gates. Pipeline here has CI only; CD is a documented controlled extension.
11. **Model governance?** Record owner, version, dataset hash, evaluation, limitations, approval, audit events, change ticket, rollback plan and retention. Never deserialize untrusted joblib artifacts.
12. **LLM security?** Enforce document access before retrieval, minimize secrets, isolate instructions from content, filter logs, use allowlisted tools (none here), validate grounded output and obtain approval for actions. Prompt instructions do not guarantee attack resistance.
13. **Azure ML vs Kubernetes?** Managed ML endpoints simplify model hosting; Kubernetes offers control for multi-service workloads. Both require monitoring, authorization, cost management and deployment governance.
14. **How do you optimize inference cost?** Benchmark latency/throughput and accuracy at realistic traffic; use a simpler CPU model if sufficient; cache embeddings, cap tokens, right-size nodes, and avoid idle endpoints.
15. **How do you demonstrate production experience honestly?** Explain what is locally tested, what was implemented as a template, and what you still need to validate in a real environment. Do not claim the lab as employer production experience.

## Practical exercises (14 days)
Day 1 Python/venv, API and dashboard. Day 2 SQL queries and telemetry schema. Day 3 train/validation/test split and leakage. Day 4 algorithms, confusion matrix and threshold. Day 5 model artifact checksums and rollback drill. Day 6 TF-IDF retrieval tests. Day 7 semantic embeddings and approved LLM API using nonconfidential data. Day 8 FAISS and 20-question evaluation set. Day 9 MLflow experiments. Day 10 Docker build and check non-root serving. Day 11 kind Kubernetes probes and HPA. Day 12 Azure ML deployment (only after cost and access approval). Day 13 latency benchmark and prompt injection evaluation. Day 14 mock interview and GitHub portfolio evidence.

## Portfolio evidence checklist
- [ ] Record running dashboard screenshot
- [ ] Export actual evaluation report and confusion matrix
- [ ] Demonstrate /predict and /ask with sources
- [ ] Record local integration tests and negative cases
- [ ] Capture MLflow run (optional)
- [ ] Verify Docker and Kubernetes deployment in your own environment
- [ ] Capture Azure endpoint scoring result and remove paid resources
- [ ] Write measured latency and throughput results
- [ ] Add limitations, risks, and architecture to README
