# Deployment & production engineering labs

## Local Docker
Run `docker compose up --build` and visit http://127.0.0.1:8000. Stop with `docker compose down`. The image trains a synthetic model during build for a repeatable portfolio demo. In a real release, train in a separate controlled job, approve the artifact, and build a serving image with that immutable artifact rather than retraining at build time.

## Kubernetes (local cluster)
Use a local cluster you control with metrics-server for HPA. Build and load the image according to your local cluster's instructions. Example for kind:
```bash
docker build -t avitechno-aiops:1.0 .
kind load docker-image avitechno-aiops:1.0
kubectl create namespace aiops
# Replace placeholder with a unique random secret; do not commit it.
kubectl -n aiops create secret generic avitechno-secrets --from-literal=api-key='REPLACE_WITH_RANDOM_SECRET'
kubectl -n aiops apply -f deploy/k8s/app.yaml
kubectl -n aiops rollout status deployment/avitechno-aiops
kubectl -n aiops port-forward service/avitechno-aiops 8000:8000
```
Access the dashboard using the configured secret. Inspect `kubectl -n aiops get pods,hpa`. HPA needs a resource metrics API. Do not expose the service directly to the internet. For production use ingress TLS, OIDC/RBAC, rate limits, private networking, network policy, external secret store, immutable signed image digest and centralized metrics. Drift counters are per process and reset on restart; aggregate and persist data externally.

Rollout: build a new image with a newly approved model, publish to a private registry, pin immutable digests, then set the image with `kubectl -n aiops set image deployment/avitechno-aiops api=REGISTRY/IMAGE@sha256:DIGEST`. Review health and quality; use `kubectl -n aiops rollout undo deployment/avitechno-aiops` if necessary. Delete only the lab namespace after collecting evidence if you no longer need it.

## Azure Machine Learning managed online endpoint (recommended first cloud lab)
Prerequisites: your own Azure ML workspace, Azure Container Registry (ACR), authorized contributor permissions, CLI with ML extension, sufficient VM quota, and approval for cloud charges. No cloud resources are created by this package.

1. Use a disposable resource group/workspace. Build and test the image locally.
2. Push it to your authorized private ACR. Ensure managed identity has image pull permission. Prefer image digest.
3. Replace YOUR_ACR in deploy/azure/deployment.yaml. Pick an available instance SKU and a globally unique endpoint name in both YAML files. Configure network restrictions and key authentication; do not use public ingress for sensitive data. The Azure endpoint authenticates requests before forwarding scoring traffic; the lab container does not require its separate X-API-Key in this managed endpoint template.
4. In a terminal with Azure CLI:
```bash
az login
az extension add -n ml
az configure --defaults group=YOUR_RG workspace=YOUR_ML_WORKSPACE
az ml online-endpoint create -f deploy/azure/endpoint.yaml
az ml online-deployment create -f deploy/azure/deployment.yaml --all-traffic
az ml online-endpoint invoke -n YOUR_ENDPOINT --request-file deploy/azure/sample-request.json
az ml online-deployment get-logs -n blue --endpoint-name YOUR_ENDPOINT
```
5. Add a green deployment, validate its model, then shift a small percentage of traffic only after approval. Observe latency, resource utilization and labels. Restore traffic to blue if regressions occur.
6. Avoid unnecessary charges: delete the dedicated demo endpoint after testing, with your own confirmation. Other resources (ACR, workspace, logs, private networking) may continue charging.

Official guide: https://learn.microsoft.com/en-us/azure/machine-learning/how-to-deploy-custom-container

## AWS and GCP extension roadmap (not deployed)
- AWS: ECR + SageMaker AI custom inference container or EKS for the entire app. SageMaker needs its own serving adapter (port 8080, /ping, /invocations, serve entrypoint); do not use the Azure deployment YAML directly. Use execution role, private endpoint, CloudWatch and model registry.
- GCP: Artifact Registry + Vertex AI custom container or GKE. Use service account with least privilege, configure platform-specific prediction health/payload contract, log metrics and monitor model quality.
- Full UI and knowledge assistant are best as independent container workloads; managed ML endpoints serve model inference, not general dashboard traffic.
AWS official contract: https://docs.aws.amazon.com/sagemaker/latest/dg/your-algorithms-inference-code.html

## CI/CD design
GitHub Actions pipeline runs data generation, candidate training, quality gate, integration tests and Docker build. The supplied workflow deliberately never deploys cloud infrastructure. Add image scanning/SBOM, digest signing, environment approval, registry push via workload identity (OIDC), staging deployment, smoke/load testing, canary and rollback in that order. Do not put long-lived cloud keys in source.

## Observability & optimization
/metrics exports per-process request count, cumulative elapsed seconds, errors; /drift measures feature mean shift from trained baseline. Aggregate latency histogram, p95/p99, error rate and throughput in a centralized collector for production. Label delayed incidents and measure rolling precision/recall, alert fatigue, calibration and business costs. Do not retrain just because a threshold fires.
Batch inference/vector requests, reuse connections, cache approved embeddings by document hash, cap context and token budget, measure cost/request and quality before enabling cheaper models. Keep PII out of telemetry/runbooks. Use approval gates and human escalation for all remediation.

## Optional MLflow
Install requirements-mlops.txt, run `python -m ml.train --mlflow`. Inspect experiments via `mlflow ui` on a private development machine. Tracks metrics, parameters and model/report artifacts. Add a separately authenticated remote tracking server and formal registry promotion for a real enterprise setup; local version pointer is the only promotion mechanism in this lab.
