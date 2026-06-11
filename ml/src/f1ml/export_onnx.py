"""Export both trained models to ONNX + emit per-model feature contracts.

Artifacts (committed to git):
  model/race.onnx + model/race.features.json
  model/prequali.onnx + model/prequali.features.json

Parity gate per model: onnxruntime output must match XGBoost within 1e-4
AND produce identical per-race orderings, else the export fails loudly.

Run:  uv run python -m f1ml.export_onnx
"""

from __future__ import annotations

import json
import sys
from datetime import date

import numpy as np
import onnxruntime as rt
import pandas as pd
import xgboost as xgb
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType

from .db import ARTIFACTS_DIR, MODEL_DIR
from .features import FILL_MISSING, MODELS, features_sql_sha256

INPUT_NAME = "input"


def export_one(name: str, columns: list[str], df: pd.DataFrame) -> None:
    model = xgb.XGBRegressor()
    model.load_model(ARTIFACTS_DIR / f"model_{name}.json")

    onnx_model = convert_xgboost(
        model,
        initial_types=[(INPUT_NAME, FloatTensorType([None, len(columns)]))],
        target_opset=15,
    )
    onnx_path = MODEL_DIR / f"{name}.onnx"
    onnx_path.write_bytes(onnx_model.SerializeToString())

    sample = df.sample(n=min(500, len(df)), random_state=7)
    x = sample[columns].to_numpy(dtype=np.float32)
    xgb_pred = model.predict(x)
    sess = rt.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_pred = sess.run(None, {INPUT_NAME: x})[0].ravel()

    max_diff = float(np.max(np.abs(onnx_pred - xgb_pred)))
    if max_diff >= 1e-4:
        sys.exit(f"PARITY FAIL [{name}]: max |onnx - xgb| = {max_diff}")
    sample = sample.assign(xgb=xgb_pred, onnx=onnx_pred)
    for (season, rnd), g in sample.groupby(["season", "round"]):
        if list(g["xgb"].rank(method="first")) != list(g["onnx"].rank(method="first")):
            sys.exit(f"PARITY FAIL [{name}]: ordering differs for {season} round {rnd}")

    contract = {
        "model_version": date.today().isoformat(),
        "model_name": name,
        "input_name": INPUT_NAME,
        "features": [
            {"name": c, "dtype": "float32", "fill_missing": FILL_MISSING[c]}
            for c in columns
        ],
        "features_sql_sha256": features_sql_sha256(),
        "target": "finish_position_regression",
    }
    (MODEL_DIR / f"{name}.features.json").write_text(json.dumps(contract, indent=2))
    print(f"exported {onnx_path} (parity max diff {max_diff:.2e})")


def main() -> None:
    MODEL_DIR.mkdir(exist_ok=True)
    df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    for name, columns in MODELS.items():
        export_one(name, columns, df)
    # remove the v1 single-model artifacts if present
    for stale in ("model.onnx", "features.json"):
        p = MODEL_DIR / stale
        if p.exists():
            p.unlink()
            print(f"removed stale {p.name}")


if __name__ == "__main__":
    main()
