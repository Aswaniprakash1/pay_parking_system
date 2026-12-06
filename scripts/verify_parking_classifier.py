"""Sanity-check the supplied SVC against a balanced sample of labeled crops."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.parking_occupancy import _svc_predict, load_occupancy_model

DATASET = Path(r"C:\Users\A D M I N\Downloads\archive (1)\parking")
OUTPUT = ROOT / "data" / "diagnostics" / "classifier_sanity_check.json"


def main() -> None:
    rng = np.random.default_rng(20261202)
    features, labels = [], []
    counts = {}
    for label, folder in ((0, "empty"), (1, "not_empty")):
        paths = sorted((DATASET / "clf-data" / folder).glob("*.jpg"))
        counts[folder] = len(paths)
        chosen = rng.choice(len(paths), size=min(250, len(paths)), replace=False)
        for index in chosen:
            image = cv2.imread(str(paths[int(index)]), cv2.IMREAD_COLOR)
            if image is None:
                continue
            resized = cv2.resize(image, (15, 15), interpolation=cv2.INTER_AREA)
            features.append(resized.reshape(-1).astype(np.float32) / 255.0)
            labels.append(label)
    model = load_occupancy_model()
    predictions, _ = _svc_predict(model, np.asarray(features))
    labels_array = np.asarray(labels)
    report = {
        "model_sklearn_version": model._sklearn_version,
        "model_type": "binary RBF SVC, evaluated with NumPy",
        "dataset_class_counts": counts,
        "sample_size": len(labels_array),
        "sample_selection": "250 deterministic images per class; dataset-level sanity check, not an independent holdout",
        "accuracy": float(np.mean(predictions == labels_array)),
        "empty_recall": float(np.mean(predictions[labels_array == 0] == 0)),
        "occupied_recall": float(np.mean(predictions[labels_array == 1] == 1)),
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
