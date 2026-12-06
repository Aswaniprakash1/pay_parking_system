"""Run ParkAI end-to-end on the supplied wide and cropped parking videos."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import VIDEO_PREVIEW_FPS
from modules.parking_occupancy import (
    ParkingOccupancySmoother,
    reference_mask_for_aspect,
)
from modules.parking_validation import (
    ParkingValidationTracker,
    video_validation_layouts,
)
from modules.vehicle_tracking import process_video_file
from modules.vehicle_visualization import annotate_frame


DATASET = Path(r"C:\Users\A D M I N\Downloads\archive (1)\parking")
DIAGNOSTICS = ROOT / "data" / "diagnostics"
VIDEOS = (
    "parking_1920_1080.mp4",
    "parking_crop.mp4",
)


def main() -> None:
    DIAGNOSTICS.mkdir(parents=True, exist_ok=True)
    reports = []
    for name in VIDEOS:
        source = DATASET / name
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open supplied video: {source}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.set(cv2.CAP_PROP_POS_FRAMES, min(100, max(total_frames - 1, 0)))
        ok, sample = capture.read()
        capture.release()
        if not ok:
            raise RuntimeError(f"Could not read diagnostic frame from {name}.")

        layouts = video_validation_layouts(source, width, height)
        layout = layouts[0]
        slots = layout["slots"]
        if not slots:
            raise RuntimeError(f"No slot geometry was detected for {name}.")
        mask_path = reference_mask_for_aspect(width, height)
        if mask_path is None:
            raise RuntimeError(f"No supplied reference mask matched {name}.")
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(DIAGNOSTICS / f"{Path(name).stem}_original.jpg"), sample)
        cv2.imwrite(str(DIAGNOSTICS / f"{Path(name).stem}_mask.png"), mask)

        polygon_view = sample.copy()
        for slot in slots:
            cv2.polylines(
                polygon_view,
                [np.asarray(slot["points"], dtype=np.int32)],
                True,
                (0, 220, 70),
                2 if width > 500 else 1,
                cv2.LINE_AA,
            )
        cv2.imwrite(str(DIAGNOSTICS / f"{Path(name).stem}_polygons.jpg"), polygon_view)

        tracker = ParkingValidationTracker(
            fps=fps if np.isfinite(fps) and fps > 0 else 30.0,
            initial_check_grace=True,
            require_assignment=False,
            layout_inferred=True,
        )
        classifier = ParkingOccupancySmoother(
            fps=fps if np.isfinite(fps) and fps > 0 else 30.0
        )
        final_frame: list[np.ndarray] = []

        def annotate(frame: np.ndarray, detections: list[dict]):
            states = classifier.update(frame, slots) if classifier.model is not None else None
            annotated, validated = annotate_frame(
                frame,
                detections,
                polygons=slots,
                tracker=tracker,
                slot_occupancy=states,
            )
            final_frame[:] = [annotated]
            return annotated, validated

        output = DIAGNOSTICS / f"{Path(name).stem}_annotated.mp4"
        try:
            result = process_video_file(
                source,
                output,
                annotate,
                preview_every_n_frames=max(1, round((fps or 30.0) / VIDEO_PREVIEW_FPS)),
            )
        except Exception as exc:
            report = {
                "video": name,
                "resolution": f"{width}x{height}",
                "source_frames": total_frames,
                "mask": mask_path.name,
                "mask_alignment_score": layout.get("mask_alignment_score"),
                "parking_slots": len(slots),
                "yolo_bytetrack_verified": False,
                "inference_error": f"{type(exc).__name__}: {exc}",
                "occupancy_only_diagnostic": str(
                    DIAGNOSTICS / f"{Path(name).stem}_occupancy_only.mp4"
                ),
            }
            reports.append(report)
            print(json.dumps(report, indent=2, default=str))
            continue
        if final_frame:
            cv2.imwrite(str(DIAGNOSTICS / f"{Path(name).stem}_final_annotated.jpg"), final_frame[-1])
        occupancy = classifier.summary(slots) if classifier.model is not None else None
        report = {
            "video": name,
            "resolution": f"{width}x{height}",
            "fps": fps,
            "source_frames": total_frames,
            "processed_frames": result["frame_count"],
            "vehicles_detected_per_frames_total": result["total_detections"],
            "unique_tracked_vehicles": len(result["tracked_vehicles"]),
            "mask": mask_path.name,
            "mask_alignment_score": layout.get("mask_alignment_score"),
            "layout_source": layout["source"],
            "parking_slots": len(slots),
            "classifier_available": classifier.model is not None,
            "classifier_error": classifier.error,
            "final_occupancy": occupancy,
            "vehicle_parking_summary": tracker.summary(),
            "annotated_video": str(output),
        }
        reports.append(report)
        print(json.dumps(report, indent=2, default=str))

    report_path = DIAGNOSTICS / "supplied_video_verification.json"
    report_path.write_text(json.dumps(reports, indent=2, default=str), encoding="utf-8")
    print(f"Wrote verification report: {report_path}")


if __name__ == "__main__":
    main()
