"""Train/evaluate the supplied binary slot-crop classifier.

The dataset must contain ``clf-data/empty`` and ``clf-data/not_empty`` JPEGs.
It has no vehicle bounding-box labels, so this script does not train YOLO.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle

import cv2
import numpy as np
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC


def load_dataset(dataset_root: Path) -> tuple[np.ndarray, np.ndarray]:
    samples: list[np.ndarray] = []
    labels: list[int] = []
    for label, folder in ((0, "empty"), (1, "not_empty")):
        images = sorted((dataset_root / "clf-data" / folder).glob("*.jpg"))
        if not images:
            raise FileNotFoundError(f"No JPEG crops found in clf-data/{folder}.")
        for image_path in images:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                continue
            # Match util.py's 15x15x3 BGR resize and normalized float features.
            sample = cv2.resize(image, (15, 15), interpolation=cv2.INTER_AREA)
            samples.append(sample.reshape(-1).astype(np.float32) / 255.0)
            labels.append(label)
    if len(set(labels)) != 2:
        raise ValueError("Both empty and not_empty crop classes are required.")
    return np.stack(samples), np.asarray(labels, dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_root", type=Path, help="Extracted parking/ dataset directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/models/parking_model_retrained.p"),
        help="Output pickle path; the supplied model is left untouched by default",
    )
    args = parser.parse_args()
    features, labels = load_dataset(args.dataset_root)
    train_x, test_x, train_y, test_y = train_test_split(
        features, labels, test_size=0.20, random_state=42, stratify=labels
    )
    candidate = SVC(kernel="rbf", gamma=0.01, C=1.0)
    candidate.fit(train_x, train_y)
    predictions = candidate.predict(test_x)
    print("Held-out split report (one image-level stratified split):")
    print(classification_report(
        test_y, predictions, labels=[0, 1], target_names=["empty", "occupied"],
        zero_division=0,
    ))

    # After reporting held-out performance, train the deployable model on all
    # labeled crops. Keep it separate from the supplied model until reviewed.
    final_model = SVC(kernel="rbf", gamma=0.01, C=1.0)
    final_model.fit(features, labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        pickle.dump(final_model, file, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Saved retrained classifier: {args.output}")


if __name__ == "__main__":
    main()
