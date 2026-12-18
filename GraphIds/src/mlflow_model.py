"""MLflow pyfunc wrapper so the registry holds GraphINR-IDS as a deployable artifact."""
from __future__ import annotations

import mlflow.pyfunc


class GraphINRIDSModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context) -> None:
        from src.predictor import Predictor

        self.predictor = Predictor(context.artifacts["model_dir"])

    def predict(self, context, model_input, params=None):
        import pandas as pd

        if not isinstance(model_input, pd.DataFrame):
            model_input = pd.DataFrame(model_input)
        out = self.predictor.score_dataframe(model_input)
        return [bool(x) for x in out["is_attack"]]
