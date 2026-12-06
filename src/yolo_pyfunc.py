"""MLflow wrapper so the YOLO model can live in the Unity Catalog model registry
(the registry needs a standard model format with an input/output signature)."""

from __future__ import annotations

import base64
import io
import json

import mlflow.pyfunc


class YoloModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        # Only remember where the weights are. The YOLO library is loaded on the
        # first prediction, so the model can be registered from a machine that
        # does not have ultralytics installed (the GitHub runner).
        self.weights = context.artifacts["weights"]
        self.model = None

    def _ensure_model(self):
        if self.model is None:
            from ultralytics import YOLO

            self.model = YOLO(self.weights)

    def predict(self, context, model_input, params=None):
        import pandas as pd
        from PIL import Image

        self._ensure_model()

        out = []
        for b64 in model_input["image_b64"]:
            img = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            r = self.model.predict(img, conf=0.25, verbose=False)[0]
            dets = [{"class": self.model.names[int(c)], "confidence": round(float(cf), 4),
                     "box_xywhn": [round(float(v), 4) for v in box]}
                    for c, cf, box in zip(r.boxes.cls, r.boxes.conf, r.boxes.xywhn)]
            out.append(json.dumps(dets))
        return pd.DataFrame({"detections": out})
