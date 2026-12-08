import json
import hashlib
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

ROOT = Path(__file__).resolve().parents[1]

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("AVITECHNO-Model-Registry")

MODEL_NAME = "AVITECHNO-Incident-Prediction"

version = (ROOT / "artifacts/current.txt").read_text().strip()
folder = ROOT / "artifacts" / version

report = json.loads((folder / "report.json").read_text())
model_path = folder / "model.joblib"

checksum = hashlib.sha256(model_path.read_bytes()).hexdigest()

if checksum != report["model_sha256"]:
    raise RuntimeError("Model integrity check failed")

if report["metrics"]["roc_auc"] < 0.60:
    raise RuntimeError("Model quality gate failed")

model = joblib.load(model_path)

with mlflow.start_run(run_name=f"register-{version}"):

    mlflow.log_param("local_model_version", version)
    mlflow.log_param("algorithm", report["algorithm"])
    mlflow.log_param("threshold", report["threshold"])

    mlflow.log_metrics({
        k: v for k, v in report["metrics"].items()
        if isinstance(v, (int, float))
    })

    mlflow.log_artifact(str(folder / "report.json"))

    info = mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model"
    )

    registered = mlflow.register_model(
        model_uri=info.model_uri,
        name=MODEL_NAME
    )

client = MlflowClient()

client.set_model_version_tag(
    MODEL_NAME,
    registered.version,
    "local_version",
    version
)

client.set_model_version_tag(
    MODEL_NAME,
    registered.version,
    "quality_gate",
    "passed"
)

client.set_model_version_tag(
    MODEL_NAME,
    registered.version,
    "training_data",
    "synthetic"
)

print("Model registered successfully")
print("Model name:", MODEL_NAME)
print("Registry version:", registered.version)
print("Local version:", version)
