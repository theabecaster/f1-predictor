"""Export the trained model to ONNX + emit the features.json contract.

Parity gate: predictions from onnxruntime must match XGBoost within 1e-4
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
from .features import FEATURE_COLUMNS, FILL_MISSING, features_sql_sha256

INPUT_NAME = "input"


def main() -> None:
    model = xgb.XGBRegressor()
    model.load_model(ARTIFACTS_DIR / "model.json")

    onnx_model = convert_xgboost(
        model,
        initial_types=[(INPUT_NAME, FloatTensorType([None, len(FEATURE_COLUMNS)]))],
        target_opset=15,  # onnxmltools converter ceiling; ai.onnx.ml trees are opset-1 anyway
    )
    MODEL_DIR.mkdir(exist_ok=True)
    onnx_path = MODEL_DIR / "model.onnx"
    onnx_path.write_bytes(onnx_model.SerializeToString())

    # --- parity gate ---------------------------------------------------
    df = pd.read_parquet(ARTIFACTS_DIR / "features.parquet")
    sample = df.sample(n=min(500, len(df)), random_state=7)
    x = sample[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    xgb_pred = model.predict(x)  # float32 in, so no float64 drift
    sess = rt.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_pred = sess.run(None, {INPUT_NAME: x})[0].ravel()

    max_diff = float(np.max(np.abs(onnx_pred - xgb_pred)))
    if max_diff >= 1e-4:
        sys.exit(f"PARITY FAIL: max |onnx - xgb| = {max_diff}")

    sample = sample.assign(xgb=xgb_pred, onnx=onnx_pred)
    for (season, rnd), g in sample.groupby(["season", "round"]):
        if list(g["xgb"].rank(method="first")) != list(g["onnx"].rank(method="first")):
            sys.exit(f"PARITY FAIL: ordering differs for {season} round {rnd}")

    contract = {
        "model_version": date.today().isoformat(),
        "input_name": INPUT_NAME,
        "features": [
            {"name": c, "dtype": "float32", "fill_missing": FILL_MISSING[c]}
            for c in FEATURE_COLUMNS
        ],
        "features_sql_sha256": features_sql_sha256(),
        "target": "finish_position_regression",
    }
    (MODEL_DIR / "features.json").write_text(json.dumps(contract, indent=2))
    print(f"exported {onnx_path} (parity max diff {max_diff:.2e})")
    print(f"wrote {MODEL_DIR / 'features.json'}")


if __name__ == "__main__":
    main()
