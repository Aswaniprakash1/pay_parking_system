"""Run detector-only checks on representative frames from supplied lot videos.

Example:
    python scripts/diagnose_vehicle_detector.py "C:\\Users\\A D M I N\\Desktop\\parking_system_project\\parking_1920_1080.mp4"
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

import cv2

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

from config import YOLO_CONFIDENCE, YOLO_IMAGE_SIZE, YOLO_MODEL  # noqa: E402
from modules.parking_validation import ParkingValidationTracker, video_validation_layouts  # noqa: E402
from modules.vehicle_tracking import detect_frame, get_model, reset_tracker, track_frame  # noqa: E402


def _sample_indices(frame_count: int) -> list[int]:
    """Return the requested one-based frames, always including the final frame."""
    if frame_count <= 0:
        return []
    return sorted({1, 100, 425, 600, frame_count})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="*", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_DIR / "data" / "diagnostics" / "argus_vehicle_detection",
    )
    args = parser.parse_args()
    if not args.videos:
        args.videos = [
            PROJECT_DIR / "data" / "uploads" / name for name in (
                "0ed970906a0bc886_parking_slot_video1.mp4",
                "bd93ff7456900fc0_parking_crop_1.mp4",
            )
        ]

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args.output.mkdir(parents=True, exist_ok=True)
    weights_path = Path(YOLO_MODEL).expanduser()
    if not weights_path.is_absolute():
        weights_path = (PROJECT_DIR / weights_path).resolve()
    try:
        model = get_model()
        model_error = None
        model_loaded = True
    except Exception as exc:
        model = None
        model_error = f"{type(exc).__name__}: {exc}"
        model_loaded = False
    report = {
        "model": YOLO_MODEL,
        "weights_path": str(weights_path),
        "weights_exist": weights_path.is_file(),
        "model_loaded": model_loaded,
        "model_load_error": model_error,
        "model_perspective": "ARGUS YOLO11-L trained for nadir UAV human and vehicle detection",
        "model_class_names": getattr(model, "names", {}),
        "expected_model_class_names_from_official_card": {0: "human", 1: "vehicle"},
        "confidence_threshold": YOLO_CONFIDENCE,
        "image_size": YOLO_IMAGE_SIZE,
        "preprocessing": "BGR OpenCV frame; optional aspect-ratio-preserving resize; Ultralytics prediction/tracking performs its standard letterbox; boxes rescaled to source coordinates",
        "vehicle_class_id": 1,
        "inference": "detector-only predict plus ByteTrack on each requested sample; tracker IDs from sparse samples do not establish continuous full-video tracking",
        "videos": [],
    }
    for source in args.videos:
        video_result = {"video": source.name, "samples": []}
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            video_result["error"] = "Could not open video."
            report["videos"].append(video_result)
            continue
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        video_result["reported_frames"] = frame_count
        video_result["fps"] = fps
        video_result["size"] = [width, height]
        try:
            layouts = video_validation_layouts(source, width, height, use_configured_layout=False)
            layout = layouts[0] if layouts else {"slots": [], "inferred": True, "source": "not detected"}
            parking_tracker = ParkingValidationTracker(
                fps=fps,
                initial_check_grace=True,
                require_assignment=False,
                layout_inferred=bool(layout.get("inferred", True)),
            )
            slots = layout.get("slots", [])
            video_result["slot_geometry"] = layout.get("source", "not detected")
            video_result["slot_count"] = len(slots)
        except Exception as exc:
            parking_tracker = None
            slots = []
            video_result["slot_geometry_error"] = f"{type(exc).__name__}: {exc}"
        requested_frames = _sample_indices(frame_count)
        if model_error is None:
            reset_tracker()
        for frame_number in requested_frames:
            index = frame_number - 1
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok:
                video_result["samples"].append({"frame": frame_number, "error": "Frame unreadable."})
                continue
            detections = []
            tracked = []
            validated = []
            inference_error = model_error
            tracker_error = None
            if model_error is None:
                try:
                    _, detections = detect_frame(frame)
                except Exception as exc:
                    inference_error = f"{type(exc).__name__}: {exc}"
                if inference_error is None:
                    try:
                        _, tracked = track_frame(frame, persist=True, draw_model_annotations=False)
                    except Exception as exc:
                        tracker_error = f"{type(exc).__name__}: {exc}"
                    if tracker_error is None and parking_tracker is not None:
                        try:
                            # Feed the true source frame numbers so movement speed
                            # uses elapsed video time despite sampling these frames.
                            parking_tracker.frame_number = frame_number - 1
                            validated = parking_tracker.update(tracked, slots, frame.shape)
                        except Exception as exc:
                            video_result["parking_validation_error"] = f"{type(exc).__name__}: {exc}"
            debug = frame.copy()
            for item in detections:
                x1, y1, x2, y2 = map(int, item["box"])
                label = f"V {item['confidence']:.2f}"
                font_scale = max(0.30, min(0.48, frame.shape[1] / 4000))
                cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 200, 255),
                              max(1, round(frame.shape[1] / 960)), cv2.LINE_AA)
                cv2.putText(debug, label, (x1, max(14, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX,
                            font_scale, (0, 200, 255), 1, cv2.LINE_AA)
            if inference_error:
                cv2.putText(debug, "INFERENCE FAILED", (20, 42), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 0, 255), 2, cv2.LINE_AA)
            elif not detections:
                cv2.putText(debug, "No vehicle detections", (20, 42), cv2.FONT_HERSHEY_SIMPLEX,
                            1.0, (0, 0, 255), 2, cv2.LINE_AA)
            safe_stem = source.stem.replace(" ", "_")
            image_path = args.output / f"{safe_stem}_frame_{index + 1:06d}.jpg"
            cv2.imwrite(str(image_path), debug)
            sample = {
                "frame": frame_number,
                "size": [frame.shape[1], frame.shape[0]],
                "detection_count": len(detections) if inference_error is None else None,
                "class_counts": {
                    class_name: sum(item["vehicle_type"] == class_name for item in detections)
                    for class_name in sorted({item["vehicle_type"] for item in detections})
                } if inference_error is None else None,
                "detections": [
                    {"class": item["vehicle_type"], "confidence": item["confidence"],
                     "box_xyxy": item["box"]}
                    for item in detections
                ],
                "debug_image": image_path.name,
                "tracker_detection_count": len(tracked) if tracker_error is None and inference_error is None else None,
                "tracker_id_count": sum(item.get("track_id") is not None for item in tracked),
                "tracker_results": [
                    {"track_id": item.get("track_id"), "class": item["vehicle_type"],
                     "confidence": item["confidence"], "box_xyxy": item["box"]}
                    for item in tracked
                ],
                "movement_counts": {
                    "moving": sum(item.get("moving") is True for item in validated),
                    "stationary": sum(item.get("stationary") is True for item in validated),
                    "unconfirmed": sum(item.get("moving") is None and item.get("stationary") is not True for item in validated),
                } if tracker_error is None and inference_error is None else None,
                "parking_counts": {
                    "correctly_parked": sum(item.get("validation") == "Correctly Parked" for item in validated),
                    "wrongly_parked": sum(item.get("validation") == "Wrongly Parked" for item in validated),
                    "unverified": sum(item.get("validation") == "Parking Unverified" for item in validated),
                } if tracker_error is None and inference_error is None else None,
                "inference_error": inference_error,
                "tracker_error": tracker_error,
            }
            video_result["samples"].append(sample)
            print(
                f"{source.name} frame {frame_number}: "
                f"inference_error={inference_error!r} detector="
                f"{len(detections) if inference_error is None else 'unavailable'} "
                f"tracker={len(tracked)} ids={sum(item.get('track_id') is not None for item in tracked)}"
            )
        capture.release()
        report["videos"].append(video_result)
    report_path = args.output / "detector_report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"Detector report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
