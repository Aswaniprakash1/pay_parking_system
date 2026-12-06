"""Verify mask geometry and occupancy classification without YOLO inference."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from modules.parking_occupancy import ParkingOccupancySmoother
from modules.parking_validation import video_validation_layouts
from modules.vehicle_visualization import annotate_frame

DATASET = Path(r"C:\Users\A D M I N\Downloads\archive (1)\parking")
OUTPUT_DIR = ROOT / "data" / "diagnostics"
VIDEOS = ("parking_1920_1080.mp4", "parking_crop.mp4")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    reports = []
    for name in VIDEOS:
        source = DATASET / name
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Could not open {source}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        layouts = video_validation_layouts(source, width, height)
        if not layouts or not layouts[0]["slots"]:
            raise RuntimeError(f"No validated parking mask for {name}")
        slots = layouts[0]["slots"]
        smoother = ParkingOccupancySmoother(fps=fps)
        output = OUTPUT_DIR / f"{Path(name).stem}_occupancy_only.mp4"
        temporary = output.with_name(output.stem + ".tmp.mp4")
        output_size = (width + width % 2, height + height % 2)
        encoder = imageio_ffmpeg.write_frames(
            str(temporary), output_size, fps=fps or 30,
            codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
            macro_block_size=1, output_params=["-movflags", "+faststart"],
        )
        encoder.send(None)
        frame_count = 0
        final_annotated = None
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                states = smoother.update(frame, slots) if smoother.model is not None else None
                annotated, _ = annotate_frame(
                    frame, [], polygons=slots, slot_occupancy=states
                )
                if output_size != (width, height):
                    annotated = cv2.copyMakeBorder(
                        annotated, 0, output_size[1] - height, 0,
                        output_size[0] - width, cv2.BORDER_CONSTANT,
                        value=(0, 0, 0),
                    )
                encoder.send(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB).tobytes())
                final_annotated = annotated
                frame_count += 1
        finally:
            capture.release()
            encoder.close()
        if frame_count != total:
            raise RuntimeError(f"Processed {frame_count} of {total} frames in {name}")
        if final_annotated is not None:
            cv2.imwrite(
                str(OUTPUT_DIR / f"{Path(name).stem}_final_annotated.jpg"),
                final_annotated,
            )
        states = smoother.summary(slots)
        cap = cv2.VideoCapture(str(temporary))
        output_dims = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        cap.release()
        if output_dims != output_size:
            raise RuntimeError(f"Output was resized to {output_dims}; expected {output_size}")
        temporary.replace(output)
        report = {
            "video": name,
            "resolution": f"{width}x{height}",
            "output_resolution": f"{output_dims[0]}x{output_dims[1]}",
            "frames_processed": frame_count,
            "mask": layouts[0]["source"],
            "mask_alignment_score": layouts[0].get("mask_alignment_score"),
            "slots": len(slots),
            "classifier_available": states["classifier_available"],
            "classifier_error": states["classifier_error"],
            "occupied": states["occupied_slots"],
            "vacant": states["vacant_slots"],
            "annotated_video": str(output),
        }
        reports.append(report)
        print(json.dumps(report, indent=2))
    report_path = OUTPUT_DIR / "parking_occupancy_verification.json"
    report_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
