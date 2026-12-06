"""ByteTrack integration through Ultralytics YOLO tracking."""

from collections.abc import Iterator
import logging
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import cv2
import imageio_ffmpeg
import numpy as np

from config import (
    BASE_DIR,
    MODELS_DIR,
    YOLO_IMAGE_SIZE,
    VEHICLE_CLASSES,
    YOLO_CONFIDENCE,
    YOLO_MODEL,
    VEHICLE_MODEL_CONFIGURED,
    YOLO_NMS_IOU,
)

_model: Any = None
_vehicle_class_names: dict[int, str] | None = None
_DUPLICATE_IOU = 0.82
LOGGER = logging.getLogger(__name__)


def get_model() -> Any:
    global _model, _vehicle_class_names
    if _model is None:
        configured_weights = Path(YOLO_MODEL).expanduser()
        if VEHICLE_MODEL_CONFIGURED:
            candidates = (
                (configured_weights,) if configured_weights.is_absolute()
                else (configured_weights, BASE_DIR / configured_weights, MODELS_DIR / configured_weights)
            )
            local_weights = next((candidate.resolve() for candidate in candidates if candidate.is_file()), None)
            if local_weights is None:
                raise RuntimeError(
                    f"VEHICLE_MODEL is configured as '{YOLO_MODEL}', but that weights file does not exist. "
                    f"Place it at that path or under {MODELS_DIR}, then restart the app."
                )
        else:
            # Resolve the project-root copy before letting Ultralytics search its
            # cache. This makes the exact default weights file explicit in logs.
            candidates = (configured_weights, BASE_DIR / configured_weights, MODELS_DIR / configured_weights)
            local_weights = next(
                (candidate.resolve() for candidate in candidates if candidate.is_file()), None
            )
        try:
            from ultralytics import YOLO
        except (ImportError, OSError) as exc:
            raise RuntimeError(
                "Ultralytics could not be imported by the active ParkAI interpreter "
                f"({sys.executable}): {type(exc).__name__}: {exc}. "
                "Start ParkAI with the project environment using "
                ".\\venv\\Scripts\\python.exe -m streamlit run app.py. "
                "If Ultralytics is missing from that environment, install it with "
                ".\\venv\\Scripts\\python.exe -m pip install -r requirements.txt."
            ) from exc
        try:
            model_to_load = str(local_weights) if local_weights is not None else YOLO_MODEL
            candidate_model = YOLO(model_to_load)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load vehicle detector '{local_weights or YOLO_MODEL}': {exc}"
            ) from exc
        names = getattr(candidate_model, "names", {})
        if isinstance(names, list):
            names = dict(enumerate(names))
        loaded_weight_name = Path(local_weights or YOLO_MODEL).name.casefold()
        official_vehicle_name = (
            names.get(1) if isinstance(names, dict) else None
        )
        if (
            loaded_weight_name == "argus_yolo11l_1280.pt"
            and str(official_vehicle_name).strip().casefold() != "vehicle"
        ):
            raise RuntimeError(
                "The ARGUS YOLO11-L checkpoint must report class ID 1 as 'vehicle'; "
                f"loaded class ID 1 as {official_vehicle_name!r}."
            )
        aliases = {
            "car": "Car", "motorcycle": "Motorcycle", "motorbike": "Motorcycle",
            "bus": "Bus", "truck": "Truck", "van": "Other vehicle",
            "vehicle": "Vehicle", "automobile": "Car",
        }
        _vehicle_class_names = {
            int(class_id): aliases[str(name).strip().casefold()]
            for class_id, name in (names.items() if isinstance(names, dict) else [])
            if str(name).strip().casefold() in aliases
        }
        if not _vehicle_class_names:
            raise RuntimeError(
                f"Vehicle detector '{local_weights or YOLO_MODEL}' has no supported vehicle classes. "
                "Expected car, motorcycle/motorbike, bus, truck, van, or vehicle."
            )
        _model = candidate_model
        loaded_path = str(local_weights) if local_weights is not None else YOLO_MODEL
        message = f"Loaded vehicle detector {loaded_path}; classes={names}; vehicle_mapping={_vehicle_class_names}"
        LOGGER.info(message)
        print(f"[ParkAI] {message}")
    return _model


def reset_tracker() -> None:
    """Clear persistent ByteTrack state before processing a new uploaded video."""
    if _model is None:
        return
    predictor = getattr(_model, "predictor", None)
    for tracker in getattr(predictor, "trackers", ()):
        tracker.reset()
    if predictor is not None and hasattr(predictor, "vid_path"):
        predictor.vid_path = [None] * len(predictor.vid_path)


def track_frame(
    frame: np.ndarray,
    persist: bool = True,
    draw_model_annotations: bool = True,
    inference_width: int | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    model = get_model()
    classes = _vehicle_class_names or VEHICLE_CLASSES
    frame_height, frame_width = frame.shape[:2]
    target_width = int(inference_width or frame_width)
    scale = min(1.0, target_width / max(frame_width, 1))
    if scale < 1.0:
        inference_frame = cv2.resize(
            frame,
            (max(1, int(round(frame_width * scale))), max(1, int(round(frame_height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        inference_frame = frame
    try:
        results = model.track(
            inference_frame,
            persist=persist,
            tracker="bytetrack.yaml",
            classes=list(classes),
            conf=YOLO_CONFIDENCE,
            iou=YOLO_NMS_IOU,
            imgsz=YOLO_IMAGE_SIZE,
            agnostic_nms=True,
            verbose=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Vehicle detector '{YOLO_MODEL}' / ByteTrack inference failed: {exc}") from exc
    result = results[0]
    detections = _parse_vehicle_detections(result, scale, frame_width, frame_height, classes)
    if draw_model_annotations:
        annotated_frame = result.plot()
        if annotated_frame.shape[:2] != frame.shape[:2]:
            annotated_frame = cv2.resize(annotated_frame, (frame_width, frame_height), interpolation=cv2.INTER_LINEAR)
    else:
        annotated_frame = frame.copy()
    return annotated_frame, detections


def detect_frame(
    frame: np.ndarray,
    inference_width: int | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run detector-only inference without starting or mutating ByteTrack."""
    model = get_model()
    classes = _vehicle_class_names or VEHICLE_CLASSES
    frame_height, frame_width = frame.shape[:2]
    target_width = int(inference_width or frame_width)
    scale = min(1.0, target_width / max(frame_width, 1))
    inference_frame = (
        cv2.resize(
            frame,
            (max(1, int(round(frame_width * scale))), max(1, int(round(frame_height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1.0 else frame
    )
    try:
        result = model.predict(
            inference_frame,
            classes=list(classes),
            conf=YOLO_CONFIDENCE,
            iou=YOLO_NMS_IOU,
            imgsz=YOLO_IMAGE_SIZE,
            agnostic_nms=True,
            verbose=False,
        )[0]
    except Exception as exc:
        raise RuntimeError(f"Vehicle detector inference failed: {exc}") from exc
    detections = _parse_vehicle_detections(result, scale, frame_width, frame_height, classes)
    return frame.copy(), detections


def _parse_vehicle_detections(
    result: Any,
    scale: float,
    frame_width: int,
    frame_height: int,
    classes: dict[int, str],
) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    track_indices: dict[int, int] = {}
    if result.boxes is not None:
        boxes = result.boxes
        for index, box in enumerate(boxes):
            class_id = int(box.cls[0].item())
            if class_id not in classes:
                continue
            # Ultralytics exposes xyxy in the original input-frame coordinate
            # space. Clamp numerical edge spill without applying a second scale.
            coordinates = [float(value) / scale for value in box.xyxy[0].tolist()]
            coordinates[0] = float(np.clip(coordinates[0], 0, frame_width - 1))
            coordinates[2] = float(np.clip(coordinates[2], 0, frame_width - 1))
            coordinates[1] = float(np.clip(coordinates[1], 0, frame_height - 1))
            coordinates[3] = float(np.clip(coordinates[3], 0, frame_height - 1))
            if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
                continue
            track_id = None
            if boxes.id is not None:
                track_id = int(boxes.id[index].item())
            detection = {
                "track_id": track_id,
                "vehicle_type": classes[class_id],
                "confidence": float(box.conf[0].item()),
                "box": coordinates,
            }
            if track_id is not None and track_id in track_indices:
                previous_index = track_indices[track_id]
                if detection["confidence"] > detections[previous_index]["confidence"]:
                    detections[previous_index] = detection
                continue
            if track_id is not None:
                track_indices[track_id] = len(detections)
            detections.append(detection)
    # ByteTrack IDs can differ for duplicate predictions in crowded scenes.
    # Suppress only near-identical boxes, retaining the strongest prediction.
    detections.sort(key=lambda item: item["confidence"], reverse=True)
    unique_detections: list[dict[str, Any]] = []
    for detection in detections:
        if any(
            _box_iou(detection["box"], kept["box"]) >= _DUPLICATE_IOU
            for kept in unique_detections
        ):
            continue
        unique_detections.append(detection)
    detections = unique_detections
    return detections


def _box_iou(first: list[float], second: list[float]) -> float:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = area_first + area_second - intersection
    return intersection / union if union > 0 else 0.0


def prepare_video_preview(source: Path | str, destination: Path | str) -> None:
    """Create a browser-compatible H.264 preview without modifying the uploaded file."""
    source_path = Path(source)
    destination_path = Path(destination)
    temporary_path = destination_path.with_name(
        f"{destination_path.stem}.tmp{destination_path.suffix}"
    )
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-i",
        str(source_path),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(temporary_path),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True, text=True)
        _verify_video_file(temporary_path)
        temporary_path.replace(destination_path)
    except (OSError, subprocess.CalledProcessError, RuntimeError) as exc:
        temporary_path.unlink(missing_ok=True)
        details = exc.stderr[-1000:] if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        raise RuntimeError(f"Could not prepare the original video preview: {details}") from exc


FrameCallback = Callable[[int, int, np.ndarray, list[dict[str, Any]]], None]
SceneCallback = Callable[[int, np.ndarray], None]
TrackAnalyzer = Callable[[np.ndarray, list[dict[str, Any]]], list[dict[str, Any]]]
ProgressCallback = Callable[[int, int, float, int, list[dict[str, Any]]], None]
Annotator = Callable[
    [np.ndarray, list[dict[str, Any]]],
    tuple[np.ndarray, list[dict[str, Any]]],
]


def process_video_file(
    source: Path | str,
    destination: Path | str,
    annotate: Annotator,
    on_frame: FrameCallback | None = None,
    preview_every_n_frames: int = 1,
    scene_boundaries: list[int] | None = None,
    on_scene_change: SceneCallback | None = None,
    track_analyzer: TrackAnalyzer | None = None,
    frame_skip: int = 1,
    inference_width: int | None = None,
    stop_event: threading.Event | None = None,
    on_progress: ProgressCallback | None = None,
    max_consecutive_frame_errors: int = 5,
) -> dict[str, Any]:
    """Process sequentially to EOF, with cancellable tracking and atomic H.264 output."""
    started_at = time.monotonic()
    source_path = Path(source)
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination_path.with_name(
        f"{destination_path.stem}.tmp{destination_path.suffix}"
    )
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open uploaded video: {source_path.name}")

    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise RuntimeError("The uploaded video contains no readable frames.")

    height, width = frame.shape[:2]
    output_size = (width + width % 2, height + height % 2)
    encoder = None
    tracked_vehicles: dict[int, dict[str, Any]] = {}
    total_detections = 0
    detections_without_tracking_id = 0
    frame_number = 0
    preview_every_n_frames = max(1, int(preview_every_n_frames))
    frame_skip = max(1, int(frame_skip))
    last_preview_frame = 0
    last_annotated: np.ndarray | None = None
    last_validated: list[dict[str, Any]] = []
    total_source_errors = 0
    consecutive_frame_errors = 0
    read_retries = 0
    read_error: str | None = None
    cancelled = False
    tracking_id_warning_logged = False
    scene_boundary_set = {int(boundary) for boundary in (scene_boundaries or []) if int(boundary) > 0}
    reset_tracker()
    try:
        encoder = imageio_ffmpeg.write_frames(
            str(temporary_path),
            output_size,
            fps=fps,
            codec="libx264",
            pix_fmt_in="rgb24",
            pix_fmt_out="yuv420p",
            # Frames have already been padded to even dimensions for yuv420p.
            # imageio-ffmpeg's default 16px macroblock size otherwise rescales
            # 1920x1080 to 1920x1088 (and 380x452 to 384x464), shifting every
            # previously aligned slot polygon and vehicle box in the output.
            macro_block_size=1,
            output_params=["-preset", "veryfast", "-movflags", "+faststart"],
        )
        encoder.send(None)
        while ok:
            if stop_event is not None and stop_event.is_set():
                cancelled = True
                break
            try:
                if frame_number in scene_boundary_set and on_scene_change is not None:
                    # Scene boundaries are zero-based indices. Switch geometry
                    # and clear tracker history before this camera view.
                    on_scene_change(frame_number + 1, frame)
                    reset_tracker()
                if frame.shape[:2] != (height, width):
                    raise RuntimeError(
                        f"Video dimensions changed at frame {frame_number + 1}: "
                        f"got {frame.shape[1]}x{frame.shape[0]}, expected {width}x{height}."
                    )
                if frame_number % frame_skip == 0 or (
                    reported_frames > 0 and frame_number + 1 >= reported_frames
                ):
                    tracking_options = {
                        "persist": True,
                        "draw_model_annotations": False,
                    }
                    if inference_width is not None:
                        tracking_options["inference_width"] = inference_width
                    model_frame, detections = track_frame(frame, **tracking_options)
                    without_ids = sum(item.get("track_id") is None for item in detections)
                    detections_without_tracking_id += without_ids
                    if without_ids:
                        if not tracking_id_warning_logged:
                            LOGGER.warning(
                                "Vehicle detector returned boxes but ByteTrack assigned no IDs in %s; check tracker configuration/model compatibility.",
                                source_path.name,
                            )
                            tracking_id_warning_logged = True
                else:
                    # Keep the ByteTrack predictor and IDs alive between sampled
                    # inference calls; skipped frames still get parking overlays.
                    model_frame, detections = frame.copy(), []
                if track_analyzer is not None:
                    detections = track_analyzer(frame, detections)
                annotated, validated = annotate(model_frame, detections)
                if annotated.shape[:2] != (height, width):
                    raise RuntimeError("The annotation step changed the video frame dimensions.")
                consecutive_frame_errors = 0
            except Exception as exc:
                consecutive_frame_errors += 1
                total_source_errors += 1
                LOGGER.exception(
                    "Video analysis error at frame %d of %s (consecutive %d/%d)",
                    frame_number + 1,
                    source_path.name,
                    consecutive_frame_errors,
                    max_consecutive_frame_errors,
                )
                if consecutive_frame_errors >= max(1, int(max_consecutive_frame_errors)):
                    raise RuntimeError(
                        f"Processing stopped at frame {frame_number + 1}/{reported_frames or '?'} "
                        f"after {consecutive_frame_errors} consecutive frame errors: {exc}"
                    ) from exc
                annotated, validated = frame.copy(), []

            if output_size != (width, height):
                annotated = cv2.copyMakeBorder(
                    annotated, 0, output_size[1] - height, 0, output_size[0] - width,
                    cv2.BORDER_CONSTANT, value=(0, 0, 0),
                )
            rgb_frame = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            encoder.send(np.ascontiguousarray(rgb_frame).tobytes())

            frame_number += 1
            last_annotated = annotated
            last_validated = validated
            total_detections += len(validated)
            for detection in validated:
                track_id = detection.get("track_id")
                if track_id is not None:
                    prior = tracked_vehicles.get(int(track_id), {})
                    detection.update(
                        first_seen_frame=prior.get("first_seen_frame", frame_number),
                        last_seen_frame=frame_number,
                        last_seen_seconds=round(frame_number / fps, 2),
                    )
                    tracked_vehicles[int(track_id)] = detection
            if LOGGER.isEnabledFor(logging.DEBUG):
                LOGGER.debug(
                    "Video %s frame=%d detections=%d active_ids=%d unique_ids=%d moving=%d stationary=%d correctly_parked=%d wrongly_parked=%d",
                    source_path.name, frame_number, len(validated),
                    len({int(item['track_id']) for item in validated if item.get('track_id') is not None}),
                    len(tracked_vehicles),
                    sum(item.get("moving") is True for item in validated),
                    sum(item.get("stationary") is True for item in validated),
                    sum(item.get("validation") == "Correctly Parked" for item in validated),
                    sum(item.get("validation") == "Wrongly Parked" for item in validated),
                )
            if on_progress is not None:
                on_progress(
                    frame_number,
                    reported_frames,
                    fps,
                    total_detections,
                    validated,
                )
            if on_frame is not None and frame_number % preview_every_n_frames == 0:
                on_frame(frame_number, reported_frames, annotated, validated)
                last_preview_frame = frame_number
            ok, frame = capture.read()
            if not ok and not (stop_event is not None and stop_event.is_set()):
                # A few decoders return a transient failure on damaged frames.
                # Retry twice; if it remains unreadable before the metadata end,
                # preserve a precise incomplete result rather than claiming done.
                if reported_frames > 0 and frame_number < reported_frames and read_retries < 2:
                    read_retries += 1
                    LOGGER.warning(
                        "Video read failed after frame %d of %d in %s; retry %d/2",
                        frame_number,
                        reported_frames,
                        source_path.name,
                        read_retries,
                    )
                    ok, frame = capture.read()
                if not ok and reported_frames > 0 and frame_number < reported_frames:
                    read_error = (
                        f"OpenCV reached an unreadable frame after {frame_number} of "
                        f"{reported_frames} reported frames."
                    )
                    LOGGER.error("%s Video: %s", read_error, source_path)
            elif not ok and stop_event is not None and stop_event.is_set():
                cancelled = True

        if frame_number == 0 and cancelled:
            if encoder is not None:
                encoder.close()
                encoder = None
            temporary_path.unlink(missing_ok=True)
            return {
                "frame_count": 0,
                "reported_frame_count": reported_frames,
                "fps": fps,
                "width": width,
                "height": height,
                "processing_seconds": max(0.0, time.monotonic() - started_at),
                "cancelled": True,
                "complete": False,
                "read_error": None,
                "frame_errors": 0,
                "frame_skip": frame_skip,
                "inference_width": min(width, int(inference_width or width)),
                "tracked_vehicles": [],
                "current_vehicles": [],
                "total_unique_vehicles": 0,
                "currently_visible_vehicles": 0,
                "detections_without_tracking_id": 0,
                "total_detections": 0,
            }
        if frame_number == 0:
            raise RuntimeError("No video frames were processed.")
        # Always paint the actual final frame into the UI, even when the
        # preview cadence does not divide the source length evenly.
        if on_frame is not None and last_preview_frame != frame_number and last_annotated is not None:
            on_frame(frame_number, reported_frames, last_annotated, last_validated)
    except Exception:
        if encoder is not None:
            encoder.close()
        temporary_path.unlink(missing_ok=True)
        raise
    finally:
        capture.release()

    encoder.close()
    try:
        _verify_video_file(
            temporary_path,
            expected_frames=frame_number,
            expected_size=output_size,
        )
        temporary_path.replace(destination_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    complete = not cancelled and read_error is None and total_source_errors == 0 and (
        reported_frames <= 0 or frame_number == reported_frames
    )
    if not tracked_vehicles:
        LOGGER.info(
            "No vehicles were detected in %s using %s and classes %s. Parking-slot detection does not count as vehicle detection.",
            source_path.name, YOLO_MODEL, sorted((_vehicle_class_names or VEHICLE_CLASSES).items()),
        )
    return {
        "frame_count": frame_number,
        "reported_frame_count": reported_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "processing_seconds": max(0.0, time.monotonic() - started_at),
        "cancelled": cancelled,
        "complete": complete,
        "read_error": read_error,
        "frame_errors": total_source_errors,
        "frame_skip": frame_skip,
        "inference_width": min(width, int(inference_width or width)),
        "tracked_vehicles": list(tracked_vehicles.values()),
        "current_vehicles": [dict(item) for item in last_validated],
        "total_unique_vehicles": len(tracked_vehicles),
        "currently_visible_vehicles": len(last_validated),
        "detections_without_tracking_id": detections_without_tracking_id,
        "total_detections": total_detections,
    }


def _verify_video_file(
    path: Path,
    expected_frames: int | None = None,
    expected_size: tuple[int, int] | None = None,
) -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("The video encoder produced an empty file.")
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError("The generated MP4 could not be opened.")
        decoded_frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            decoded_frames += 1
            if expected_size is not None and frame.shape[1::-1] != expected_size:
                raise RuntimeError(
                    f"The generated MP4 changes dimensions at frame {decoded_frames}: "
                    f"got {frame.shape[1]}x{frame.shape[0]}, expected "
                    f"{expected_size[0]}x{expected_size[1]}."
                )
        if decoded_frames == 0:
            raise RuntimeError("The generated MP4 contains no playable frames.")
        if expected_frames is not None and decoded_frames != expected_frames:
            raise RuntimeError(
                f"The generated MP4 decodes to {decoded_frames} frames; "
                f"expected {expected_frames}."
            )
        if expected_size is not None:
            actual_size = (
                int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )
            if actual_size != expected_size:
                raise RuntimeError(
                    f"The generated MP4 is {actual_size[0]}x{actual_size[1]}; "
                    f"expected {expected_size[0]}x{expected_size[1]} to preserve overlay coordinates."
                )
        if expected_frames is not None:
            reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            if reported_frames and reported_frames != expected_frames:
                raise RuntimeError(
                    f"The generated MP4 reports {reported_frames} frames; "
                    f"expected {expected_frames}."
                )
    finally:
        capture.release()


def video_frames(
    source: str | int, max_seconds: int | None = None, max_frames: int | None = None
) -> Iterator[tuple[np.ndarray, list[dict[str, Any]]]]:
    import time

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    started = time.monotonic()
    frame_number = 0
    try:
        while (
            (max_frames is None or frame_number < max_frames)
            and (max_seconds is None or time.monotonic() - started < max_seconds)
        ):
            ok, frame = capture.read()
            if not ok:
                break
            frame_number += 1
            yield track_frame(frame, persist=True, draw_model_annotations=False)
    finally:
        capture.release()
