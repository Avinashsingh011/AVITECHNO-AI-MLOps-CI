import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.request import urlopen
from ml.train import ART, FEATURES

NAME = "AVITECHNO-Incident-Prediction"
CURRENT = ART / "current.txt"
PREVIOUS = ART / "previous.txt"


def validate(version):
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}-[a-f0-9]{6}", version):
        raise RuntimeError("Invalid model version")

    folder = ART / version
    report = json.loads((folder / "report.json").read_text())

    digest = hashlib.sha256(
        (folder / "model.joblib").read_bytes()
    ).hexdigest()

    if report["version"] != version:
        raise RuntimeError("Model version mismatch")

    if digest != report["model_sha256"]:
        raise RuntimeError("Checksum verification failed")

    auc = report["metrics"]["roc_auc"]

    if not math.isfinite(auc) or auc < 0.60:
        raise RuntimeError("Quality gate failed")

    if report["features"] != FEATURES:
        raise RuntimeError("Feature schema mismatch")

    print("Checksum: VERIFIED")
    print("Quality gate: PASSED")

    return report


def resolve_champion():
    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    client = MlflowClient()

    aliases = client.get_registered_model(NAME).aliases
    registry_version = str(aliases.get("champion", "1"))

    model = client.get_model_version(NAME, registry_version)

    if model.status != "READY":
        raise RuntimeError("Registry model is not READY")

    run = client.get_run(model.run_id)

    if run.info.status != "FINISHED":
        raise RuntimeError("Registry run is not FINISHED")

    version = run.data.params["local_model_version"]
    report = validate(version)

    if not math.isclose(
        run.data.metrics["roc_auc"],
        report["metrics"]["roc_auc"]
    ):
        raise RuntimeError("Registry metric mismatch")

    tags = {
        "local_version": version,
        "quality_gate": "passed",
        "model_sha256": report["model_sha256"],
        "training_data": "synthetic",
        "environment": "development"
    }

    for key, value in tags.items():
        existing = model.tags.get(key)

        if existing is not None and existing != value:
            raise RuntimeError(f"Registry tag mismatch: {key}")

    for key, value in tags.items():
        client.set_model_version_tag(
            NAME, registry_version, key, value
        )

    if "champion" not in aliases:
        client.set_registered_model_alias(
            NAME, "champion", registry_version
        )

    print("Registry version:", registry_version)
    print("Champion model:", version)

    return version


def smoke_test(version):
    from fastapi.testclient import TestClient
    from app.main import app

    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)

        shutil.copytree(ART / version, root / version)
        (root / "current.txt").write_text(version)

        headers = {
            "X-API-Key": os.getenv("APP_API_KEY", "")
        }

        with patch("app.main.ART", root):
            with TestClient(app) as client:
                ready = client.get("/readyz")
                ready.raise_for_status()

                if ready.json()["model_version"] != version:
                    raise RuntimeError("Readiness version mismatch")

                row = dict(zip(
                    FEATURES, [95, 92, 88, 250, 8, 5]
                ))

                result = client.post(
                    "/predict", json=row, headers=headers
                )

                result.raise_for_status()

                prediction = result.json()

                if prediction["model_version"] != version:
                    raise RuntimeError("Prediction version mismatch")

                if not 0 <= prediction["incident_probability"] <= 1:
                    raise RuntimeError("Invalid prediction")

    print("Deployment smoke test: PASSED")


def atomic_write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(value)
    temp.replace(path)


def activate(version, action):
    validate(version)
    smoke_test(version)

    old = CURRENT.read_text().strip()

    if old != version:
        atomic_write(PREVIOUS, old)
        atomic_write(CURRENT, version)

    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "previous": old,
        "target": version,
        "status": "validated"
    }

    with (ART / "deployment_audit.jsonl").open("a") as log:
        log.write(json.dumps(event) + "\n")

    print("Previous version:", old)
    print("Active artifact:", version)

    if old == version:
        print("No artifact change. Restart may not be needed.")
    else:
        print("Restart FastAPI to activate the model.")


def verify():
    expected = CURRENT.read_text().strip()

    with urlopen(
        "http://127.0.0.1:8000/readyz", timeout=5
    ) as response:
        live = json.load(response)

    if live["model_version"] != expected:
        raise RuntimeError("API is serving a different model")

    print("Live model:", live["model_version"])
    print("Live deployment: VERIFIED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "action", choices=["deploy", "rollback", "verify"]
    )

    args = parser.parse_args()

    if args.action == "deploy":
        activate(resolve_champion(), "deploy")

    elif args.action == "rollback":
        if not PREVIOUS.exists():
            raise RuntimeError("No previous deployment available")

        activate(PREVIOUS.read_text().strip(), "rollback")

    else:
        verify()
