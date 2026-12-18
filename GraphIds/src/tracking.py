"""MLflow tracking configuration for GraphINR-IDS."""
import os

import mlflow

EXPERIMENT = "graphinr-ids"


def setup_mlflow() -> None:
    """Point MLflow at a local SQLite backend (runs + model registry) unless overridden."""
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    mlflow.set_experiment(EXPERIMENT)
