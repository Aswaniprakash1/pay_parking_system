"""Mask-derived parking-slot geometry and lightweight occupancy classification.

The supplied Kaggle model is a binary RBF-SVC for cropped slot images. It is
loaded through an allowlisted unpickler and evaluated with NumPy, so loading
the old scikit-learn 1.1.3 pickle does not require importing compiled sklearn
extensions or running arbitrary pickle globals.
"""

from __future__ import annotations

from collections import deque
from functools import lru_cache
from pathlib import Path
import pickle
from typing import Any

import cv2
import numpy as np

from config import PARKING_OCCUPANCY_MODEL, PARKING_REFERENCE_DIR


class _SVCState:
    """Inert target for the SVC state stored in the supplied pickle."""

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)


class _RestrictedModelUnpickler(pickle.Unpickler):
    """Read only the NumPy arrays and SVC state required by this model."""

    _NUMPY_GLOBALS = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("sklearn.svm._classes", "SVC"):
            return _SVCState
        if (module, name) in self._NUMPY_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Model references unsupported global {module}.{name}")


@lru_cache(maxsize=4)
def _load_svc(path: str, modified_ns: int) -> _SVCState:
    del modified_ns
    with Path(path).open("rb") as file:
        model = _RestrictedModelUnpickler(file).load()
    required = ("support_vectors_", "dual_coef_", "intercept_", "_gamma", "classes_")
    if not all(hasattr(model, field) for field in required):
        raise ValueError("Parking occupancy model is missing required SVC data.")
    if model.kernel != "rbf" or len(model.classes_) != 2:
        raise ValueError("Parking occupancy model must be a binary RBF support-vector classifier.")
    if model.support_vectors_.ndim != 2 or model.support_vectors_.shape[1] != 15 * 15 * 3:
        raise ValueError("Parking occupancy model expects 15x15 BGR slot crops.")
    return model


def load_occupancy_model(path: Path | str = PARKING_OCCUPANCY_MODEL) -> _SVCState:
    model_path = Path(path).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Parking occupancy model not found: {model_path}")
    return _load_svc(str(model_path), model_path.stat().st_mtime_ns)


def _svc_predict(model: _SVCState, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate binary RBF-SVC decisions using the serialized support vectors."""
    samples = np.asarray(features, dtype=np.float64)
    support = np.asarray(model.support_vectors_, dtype=np.float64)
    dual = np.asarray(model.dual_coef_[0], dtype=np.float64)
    support_norm = np.einsum("ij,ij->i", support, support)
    sample_norm = np.einsum("ij,ij->i", samples, samples)[:, None]
    distances = np.maximum(sample_norm + support_norm[None, :] - 2.0 * samples @ support.T, 0.0)
    decisions = np.exp(-float(model._gamma) * distances) @ dual
    decisions += float(model.intercept_[0])
    labels = np.where(decisions > 0.0, model.classes_[1], model.classes_[0])
    return labels.astype(np.int64), decisions


def _mask_paths() -> tuple[Path, ...]:
    return (
        PARKING_REFERENCE_DIR / "mask_1920_1080.png",
        PARKING_REFERENCE_DIR / "mask_crop.png",
    )


def load_mask_slot_polygons(
    mask_path: str | Path,
    width: int,
    height: int,
    slot_id_prefix: str = "PARK-",
) -> list[dict[str, Any]]:
    """Extract one polygon per connected white mask region and scale to frame."""
    if width <= 0 or height <= 0:
        return []
    path = Path(mask_path)
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return []
    source_h, source_w = mask.shape[:2]
    source_ratio = source_w / source_h
    frame_ratio = width / height
    # Stretching a mask from another camera view creates plausible-looking but
    # incorrect slot boxes. Only scale when the aspect ratios agree closely.
    if abs(source_ratio - frame_ratio) / max(source_ratio, frame_ratio) > 0.012:
        return []
    if (source_w, source_h) != (width, height):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    binary = np.where(mask >= 128, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    areas = [float(cv2.contourArea(contour)) for contour in contours]
    if not areas:
        return []
    min_area = max(32.0, float(np.median(areas)) * 0.12, width * height * 0.00002)
    kept = [contour for contour, area in zip(contours, areas) if area >= min_area]
    kept.sort(key=lambda contour: (
        float(cv2.boundingRect(contour)[1]) + cv2.boundingRect(contour)[3] / 2.0,
        float(cv2.boundingRect(contour)[0]) + cv2.boundingRect(contour)[2] / 2.0,
    ))
    slots = []
    for index, contour in enumerate(kept, start=1):
        epsilon = max(1.0, cv2.arcLength(contour, True) * 0.012)
        polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(polygon) < 4:
            rect = cv2.boxPoints(cv2.minAreaRect(contour))
            polygon = np.rint(rect).astype(np.int32)
        polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
        polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
        if len(polygon) < 4 or abs(float(cv2.contourArea(polygon))) < min_area:
            continue
        slots.append({
            "slot_id": f"{slot_id_prefix}{index:03d}",
            "compatible_vehicle_type": "Any",
            "points": polygon.astype(np.int32),
            "geometry_source": path.name,
        })
    # Re-number after any contour rejected by the polygon validity checks.
    for index, slot in enumerate(slots, start=1):
        slot["slot_id"] = f"{slot_id_prefix}{index:03d}"
    return slots


def reference_mask_for_aspect(width: int, height: int) -> Path | None:
    """Return the supplied camera mask with a compatible aspect ratio."""
    if width <= 0 or height <= 0:
        return None
    ratio = width / height
    candidates = []
    for path in _mask_paths():
        if not path.is_file():
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        h, w = mask.shape[:2]
        difference = abs((w / h) - ratio) / max(w / h, ratio)
        if difference <= 0.012:
            candidates.append((difference, path))
    return min(candidates, default=(0.0, None), key=lambda item: item[0])[1]


def reference_view_match(
    frame: np.ndarray,
    mask_path: str | Path,
) -> tuple[bool, dict[str, float]]:
    """Check static visual features against the camera view that owns a mask.

    Aspect ratio and parking-line edges alone can accept another lot with a
    similar layout. ORB feature correspondences must also map the supplied
    reference frame to the uploaded frame with a near-identity transform.
    """
    mask_name = Path(mask_path).name
    reference_name = {
        "mask_1920_1080.png": "reference_full.jpg",
        "mask_crop.png": "reference_crop.jpg",
    }.get(mask_name)
    if reference_name is None:
        return False, {"inliers": 0.0, "coverage": 0.0, "displacement": 1.0}
    reference = cv2.imread(str(PARKING_REFERENCE_DIR / reference_name), cv2.IMREAD_COLOR)
    if reference is None:
        return False, {"inliers": 0.0, "coverage": 0.0, "displacement": 1.0}
    frame_h, frame_w = frame.shape[:2]
    ref_h, ref_w = reference.shape[:2]
    if abs((frame_w / frame_h) - (ref_w / ref_h)) > 0.012:
        return False, {"inliers": 0.0, "coverage": 0.0, "displacement": 1.0}
    target_w = min(800, frame_w)
    target_h = max(1, int(round(frame_h * target_w / frame_w)))
    query = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
    reference = cv2.resize(reference, (target_w, target_h), interpolation=cv2.INTER_AREA)
    orb = cv2.ORB_create(nfeatures=1600, fastThreshold=8)
    ref_points, ref_desc = orb.detectAndCompute(cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY), None)
    query_points, query_desc = orb.detectAndCompute(cv2.cvtColor(query, cv2.COLOR_BGR2GRAY), None)
    failed = {"inliers": 0.0, "coverage": 0.0, "displacement": 1.0}
    if ref_desc is None or query_desc is None:
        return False, failed
    pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(ref_desc, query_desc, k=2)
    good = [
        pair[0] for pair in pairs
        if len(pair) == 2 and pair[0].distance < 0.74 * pair[1].distance
    ]
    if len(good) < 20:
        return False, {**failed, "matches": float(len(good))}
    source = np.float32([ref_points[match.queryIdx].pt for match in good])
    target = np.float32([query_points[match.trainIdx].pt for match in good])
    homography, inlier_mask = cv2.findHomography(source, target, cv2.RANSAC, 3.0)
    if homography is None or inlier_mask is None:
        return False, {**failed, "matches": float(len(good))}
    inliers = inlier_mask.ravel().astype(bool)
    count = int(inliers.sum())
    coverage = (
        float(cv2.contourArea(cv2.convexHull(target[inliers]))) / (target_w * target_h)
        if count >= 3 else 0.0
    )
    corners = np.float32([[
        [0, 0], [target_w - 1, 0],
        [target_w - 1, target_h - 1], [0, target_h - 1],
    ]])
    moved = cv2.perspectiveTransform(corners, homography)[0]
    displacement = float(
        np.mean(np.linalg.norm(moved - corners[0], axis=1))
        / max(float(np.hypot(target_w, target_h)), 1.0)
    )
    matched = count >= 40 and coverage >= 0.10 and displacement <= 0.08
    return matched, {
        "matches": float(len(good)),
        "inliers": float(count),
        "inlier_ratio": float(count / len(good)),
        "coverage": coverage,
        "displacement": displacement,
    }


def mask_alignment_score(
    frames: list[np.ndarray], slots: list[dict[str, Any]],
) -> float:
    """Measure visible frame edges near mask boundaries over sampled frames."""
    if not frames or not slots:
        return 0.0
    perimeter_points = []
    for slot in slots:
        points = np.asarray(slot["points"], dtype=np.int32).reshape(-1, 1, 2)
        contour = points.reshape(-1, 2)
        # Sample the polygon edges densely, then cap the work for very large masks.
        sampled = []
        for first, second in zip(contour, np.roll(contour, -1, axis=0)):
            length = int(max(abs(int(second[0] - first[0])), abs(int(second[1] - first[1]))))
            count = max(2, min(80, length // 4 + 1))
            t = np.linspace(0.0, 1.0, count, endpoint=False)[:, None]
            sampled.append(np.rint(first + t * (second - first)).astype(np.int32))
        if sampled:
            perimeter_points.append(np.concatenate(sampled, axis=0))
    if not perimeter_points:
        return 0.0
    points = np.concatenate(perimeter_points, axis=0)
    if len(points) > 24000:
        points = points[np.linspace(0, len(points) - 1, 24000).astype(np.int32)]
    scores = []
    for frame in frames:
        height, width = frame.shape[:2]
        valid = (
            (points[:, 0] >= 0) & (points[:, 0] < width)
            & (points[:, 1] >= 0) & (points[:, 1] < height)
        )
        locations = points[valid]
        if not len(locations):
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        edges = cv2.Canny(gray, 50, 150)
        distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
        edge_support = np.mean(distance[locations[:, 1], locations[:, 0]] <= 3.5)
        scores.append(float(edge_support))
    return float(np.mean(scores)) if scores else 0.0


def reference_mask_video_layout(
    source: str | Path,
    width: int,
    height: int,
    *,
    start_frame: int = 0,
    end_frame: int | None = None,
    min_alignment: float = 0.60,
) -> tuple[list[dict[str, Any]], str, float]:
    """Use a supplied mask only when its shape and sampled frame edges agree."""
    if not Path(source).is_file():
        return [], "not detected", 0.0
    mask_path = reference_mask_for_aspect(width, height)
    if mask_path is None:
        return [], "not detected", 0.0
    slots = load_mask_slot_polygons(mask_path, width, height)
    if not slots:
        return [], "not detected", 0.0
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        return [], "not detected", 0.0
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    start = max(0, min(int(start_frame), max(total - 1, 0)))
    end = min(max(start + 1, int(end_frame) if end_frame is not None else total), total)
    # Three time-separated samples keep mask alignment robust while avoiding
    # five slow random seeks through long inter-frame-compressed uploads.
    indices = np.unique(np.linspace(start, max(start, end - 1), 3).astype(int))
    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok and frame is not None:
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(frame)
    capture.release()
    score = mask_alignment_score(frames, slots)
    view_matches = [
        reference_view_match(frame, mask_path)[0] for frame in frames
    ]
    match_count = sum(view_matches)
    required_matches = max(2, int(np.ceil(len(view_matches) * 0.40)))
    if score < min_alignment or match_count < required_matches:
        return [], "not detected", score
    return slots, f"supplied mask · {mask_path.name} · view {match_count}/{len(view_matches)}", score


class ParkingOccupancySmoother:
    """Classify each slot periodically and suppress short-lived status changes."""

    def __init__(
        self,
        fps: float = 30.0,
        model_path: str | Path = PARKING_OCCUPANCY_MODEL,
        sample_seconds: float = 0.5,
        history_size: int = 5,
    ) -> None:
        self.model_path = Path(model_path)
        self.sample_every = max(1, int(round(max(float(fps), 1.0) * sample_seconds)))
        self.history_size = max(3, int(history_size))
        self.frame_number = 0
        self.history: dict[str, deque[int]] = {}
        self.statuses: dict[str, str] = {}
        self.previous_slot_crops: dict[str, np.ndarray] = {}
        self.model: _SVCState | None = None
        self.error: str | None = None
        try:
            self.model = load_occupancy_model(self.model_path)
        except (OSError, ValueError, pickle.UnpicklingError) as exc:
            self.error = str(exc)

    def reset(self) -> None:
        self.frame_number = 0
        self.history.clear()
        self.statuses.clear()
        self.previous_slot_crops.clear()

    def update(
        self,
        frame: np.ndarray,
        slots: list[dict[str, Any]],
        *,
        force: bool = False,
        moving_slot_ids: set[str] | None = None,
    ) -> dict[str, str]:
        self.frame_number += 1
        if self.model is None or not slots:
            return self._states_for(slots)
        if not force and self.frame_number % self.sample_every:
            return self._states_for(slots)
        height, width = frame.shape[:2]
        moving_slot_ids = moving_slot_ids or set()
        crops, slot_ids = [], []
        visual_motion_ids: set[str] = set()
        for slot in slots:
            polygon = np.asarray(slot["points"], dtype=np.int32)
            x, y, crop_w, crop_h = cv2.boundingRect(polygon)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(width, x + crop_w), min(height, y + crop_h)
            if x1 <= x0 or y1 <= y0:
                continue
            crop = frame[y0:y1, x0:x1]
            resized = cv2.resize(crop, (15, 15), interpolation=cv2.INTER_AREA)
            gray_crop = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            previous_crop = self.previous_slot_crops.get(slot["slot_id"])
            if previous_crop is not None:
                change = float(cv2.absdiff(gray_crop, previous_crop).mean()) / 255.0
                if change >= 0.12:
                    visual_motion_ids.add(slot["slot_id"])
            self.previous_slot_crops[slot["slot_id"]] = gray_crop
            crops.append(resized.reshape(-1).astype(np.float32) / 255.0)
            slot_ids.append(slot["slot_id"])
        if not crops:
            return self._states_for(slots)
        predictions, _ = _svc_predict(self.model, np.asarray(crops))
        active_ids = set(slot_ids)
        for slot_id, prediction in zip(slot_ids, predictions):
            # A passing vehicle can cover a slot crop briefly. Keep the
            # classifier history unchanged for bays containing a tracked
            # moving vehicle; the tracker will confirm occupancy after it stops.
            if slot_id in moving_slot_ids or slot_id in visual_motion_ids:
                continue
            history = self.history.setdefault(slot_id, deque(maxlen=self.history_size))
            history.append(int(prediction))  # supplied labels: 0 empty, 1 occupied
            occupied_votes = sum(history)
            required = max(2, int(np.ceil(len(history) * 0.60)))
            empty_votes = len(history) - occupied_votes
            if occupied_votes >= required:
                self.statuses[slot_id] = "OCCUPIED"
            elif empty_votes >= required:
                self.statuses[slot_id] = "VACANT"
        for stale_id in set(self.history) - active_ids:
            self.history.pop(stale_id, None)
            self.statuses.pop(stale_id, None)
            self.previous_slot_crops.pop(stale_id, None)
        return self._states_for(slots)

    def _states_for(self, slots: list[dict[str, Any]]) -> dict[str, str]:
        return {
            slot["slot_id"]: self.statuses.get(slot["slot_id"], "PENDING")
            for slot in slots
        }

    def summary(self, slots: list[dict[str, Any]]) -> dict[str, Any]:
        states = {
            slot["slot_id"]: self.statuses.get(slot["slot_id"], "PENDING")
            for slot in slots
        }
        occupied = sum(value == "OCCUPIED" for value in states.values())
        vacant = sum(value == "VACANT" for value in states.values())
        return {
            "total_slots": len(states),
            "occupied_slots": occupied,
            "vacant_slots": vacant,
            "occupancy_percent": round(100.0 * occupied / len(states), 1)
            if states and occupied + vacant == len(states) else None,
            "slots": states,
            "classifier_available": self.model is not None,
            "classifier_error": self.error,
        }

