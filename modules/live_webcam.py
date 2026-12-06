"""OpenCV webcam capture with the shared YOLO, tracking and parking engine."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import imageio_ffmpeg
import numpy as np
import streamlit as st
from streamlit_autorefresh import st_autorefresh

from config import UPLOADS_DIR, VIDEO_PREVIEW_FPS
from modules.parking_line_detection import detect_parking_slots_from_frames
from modules.database import database
from modules.parking_validation import (
    ParkingValidationTracker,
    load_slot_polygons,
)
from modules.parking_occupancy import (
    ParkingOccupancySmoother,
    mask_alignment_score,
    reference_mask_for_aspect,
    load_mask_slot_polygons,
)
from modules.vehicle_ids import display_vehicle_id
from modules.vehicle_tracking import reset_tracker, track_frame
from modules.vehicle_visualization import annotate_frame


class OpenCVCameraManager:
    """Own one process-wide camera and release it after idle/navigation."""

    def __init__(self, idle_timeout_seconds: float = 30.0) -> None:
        self._lock = threading.RLock()
        self._capture: cv2.VideoCapture | None = None
        self._owner: str | None = None
        self._last_activity = 0.0
        self._idle_timeout = idle_timeout_seconds
        self._shutdown = threading.Event()
        self._watchdog = threading.Thread(
            target=self._watch_idle_camera,
            name="parkai-camera-watchdog",
            daemon=True,
        )
        self._watchdog.start()

    def start(self, owner: str, device_index: int = 0) -> None:
        with self._lock:
            if self._capture is not None and self._capture.isOpened():
                if self._owner == owner:
                    self._last_activity = time.monotonic()
                    return
                raise RuntimeError("The webcam is already in use by another ParkAI session.")
            self._release_locked()
            capture = cv2.VideoCapture(device_index, cv2.CAP_DSHOW)
            if not capture.isOpened():
                capture.release()
                raise RuntimeError(
                    "Could not open webcam 0 with DirectShow. Check camera permission, "
                    "close other camera apps, and try again."
                )
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._capture = capture
            self._owner = owner
            self._last_activity = time.monotonic()

    def read(self, owner: str) -> np.ndarray:
        with self._lock:
            if self._capture is None or not self._capture.isOpened() or self._owner != owner:
                raise RuntimeError("The webcam is not active for this session. Start the camera first.")
            ok, frame = self._capture.read()
            self._last_activity = time.monotonic()
            if not ok or frame is None:
                self._release_locked()
                raise RuntimeError("The webcam stopped returning frames. Restart the camera.")
            return frame

    def stop(self, owner: str | None = None) -> None:
        with self._lock:
            if owner is not None and self._owner not in {None, owner}:
                return
            self._release_locked()

    def _release_locked(self) -> None:
        capture, self._capture = self._capture, None
        self._owner = None
        self._last_activity = 0.0
        if capture is not None:
            capture.release()

    def _watch_idle_camera(self) -> None:
        while not self._shutdown.wait(0.5):
            with self._lock:
                if (
                    self._capture is not None
                    and time.monotonic() - self._last_activity > self._idle_timeout
                ):
                    self._release_locked()

    def shutdown(self) -> None:
        self._shutdown.set()
        self.stop()


_camera_manager = OpenCVCameraManager()


def stop_live_webcam(owner: str | None = None) -> None:
    """Stop the camera and processor associated with the current Streamlit session."""
    _camera_manager.stop(owner)
    processor = st.session_state.pop("parkai_live_processor", None)
    if processor is not None:
        snapshot = processor.snapshot()
        processor.stop()
        st.session_state["last_detection"] = snapshot["unique_vehicles"]
        st.session_state["last_current_vehicles"] = snapshot.get("current_vehicles", [])
        parking_summary = snapshot["parking_summary"]
        parking_summary["layout_source"] = snapshot["layout_source"]
        parking_summary["stationary_seconds"] = (
            processor._parking_tracker.stationary_frames / processor._parking_tracker.fps
        )
        st.session_state["last_parking_summary"] = parking_summary
        try:
            database.save_slot_observations(
                parking_summary.get("slots", {}), source_key="live-webcam-final"
            )
            if snapshot["unique_vehicles"]:
                database.save_detection_events(processor.source_key, snapshot["unique_vehicles"])
            st.session_state.pop("parkai_live_cleanup_error", None)
        except Exception as exc:
            st.session_state["parkai_live_cleanup_error"] = (
                f"Camera and recording stopped, but final statistics were not saved: {exc}"
            )
        recording_path = processor.recording_path
        if recording_path is not None and recording_path.is_file():
            st.session_state["parkai_live_recording_path"] = str(recording_path)
            st.session_state["parkai_live_recorded_frames"] = processor.recorded_frames
        else:
            st.session_state.pop("parkai_live_recording_path", None)
        if processor._recording_error:
            st.session_state["parkai_live_recording_error"] = processor._recording_error
        else:
            st.session_state.pop("parkai_live_recording_error", None)
    st.session_state["parkai_live_active"] = False


class LiveVehicleFrameProcessor:
    """Calibrate once, then process sequential camera frames consistently."""

    def __init__(
        self,
        recording_path: Path | None = None,
        recording_fps: float = float(VIDEO_PREVIEW_FPS),
    ) -> None:
        self._lock = threading.Lock()
        self._process_lock = threading.Lock()
        self._stopped = False
        self._current_count = 0
        self._current_vehicles: list[dict[str, Any]] = []
        self._frame_count = 0
        self._unique_vehicles: dict[int, dict[str, Any]] = {}
        self._recorded_violations: set[tuple[int, str | None]] = set()
        self.source_key = f"webcam-{uuid4().hex}"
        self._last_error: str | None = None
        self._processing_fps = 5.0
        self._last_process_started_at: float | None = None
        self._parking_tracker = ParkingValidationTracker(
            fps=self._processing_fps, initial_check_grace=True
        )
        self._occupancy_tracker = ParkingOccupancySmoother(fps=self._processing_fps)
        self._slot_occupancy: dict[str, str] = {}
        self._slot_shape: tuple[int, int] | None = None
        self._slot_polygons: list[dict[str, Any]] = []
        self._booking_layout = False
        self._layout_source = "calibrating"
        self._layout_inferred = True
        self._calibration_frames: list[np.ndarray] = []
        self._layout_calibrated = False
        self.recording_path = recording_path.resolve() if recording_path is not None else None
        self._recording_temp_path = (
            self.recording_path.with_name(f"{self.recording_path.stem}.tmp{self.recording_path.suffix}")
            if self.recording_path is not None else None
        )
        self._recording_fps = max(1.0, float(recording_fps))
        self._recording_encoder = None
        self._recording_size: tuple[int, int] | None = None
        self.recorded_frames = 0
        self._recording_error: str | None = None
        reset_tracker()

    def process(self, frame: np.ndarray) -> np.ndarray:
        # Serialize model and tracker updates even if Streamlit reruns overlap.
        with self._process_lock:
            return self._process_frame(frame)

    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        with self._lock:
            if self._stopped:
                return frame.copy()
        now = time.monotonic()
        if self._last_process_started_at is not None:
            elapsed = max(0.02, now - self._last_process_started_at)
            measured_fps = float(np.clip(1.0 / elapsed, 1.0, 30.0))
            self._processing_fps = 0.7 * self._processing_fps + 0.3 * measured_fps
            self._parking_tracker.fps = self._processing_fps
            self._parking_tracker.stationary_frames = max(
                1, int(round(self._processing_fps * 2.0))
            )
            self._parking_tracker.lost_grace_frames = max(
                1, int(round(self._processing_fps))
            )
            self._occupancy_tracker.sample_every = max(
                1, int(round(self._processing_fps * 0.5))
            )
        self._last_process_started_at = now
        try:
            raw_frame, detections = track_frame(
                frame, persist=True, draw_model_annotations=False
            )
            shape = frame.shape[:2]
            if shape != self._slot_shape:
                self._slot_shape = shape
                self._calibration_frames.clear()
                self._slot_polygons = []
                self._layout_calibrated = False
                self._occupancy_tracker.reset()
                self._slot_occupancy = {}
            if not self._layout_calibrated:
                if not self._calibration_frames or self._frame_count % 2 == 0:
                    self._calibration_frames.append(frame.copy())
                if len(self._calibration_frames) >= 9:
                    try:
                        configured = load_slot_polygons(frame.shape[1], frame.shape[0])
                    except (OSError, KeyError, ValueError):
                        configured = []
                    if configured and mask_alignment_score(
                        self._calibration_frames, configured
                    ) >= 0.60:
                        self._slot_polygons = configured
                        self._booking_layout = True
                        self._layout_source = "configured facility"
                        self._layout_inferred = False
                        self._parking_tracker = ParkingValidationTracker(
                            fps=self._processing_fps,
                            initial_check_grace=True,
                            require_assignment=True,
                        )
                    else:
                        mask_matched = False
                        mask_path = reference_mask_for_aspect(
                            frame.shape[1], frame.shape[0]
                        )
                        if mask_path is not None:
                            candidate_slots = load_mask_slot_polygons(
                                mask_path, frame.shape[1], frame.shape[0]
                            )
                            if mask_alignment_score(
                                self._calibration_frames, candidate_slots
                            ) >= 0.60:
                                self._slot_polygons = candidate_slots
                                mask_matched = True
                        if not self._slot_polygons:
                            self._slot_polygons = detect_parking_slots_from_frames(
                                self._calibration_frames
                            )
                        self._layout_source = (
                            f"supplied mask · {mask_path.name}"
                            if mask_matched and mask_path is not None
                            else "camera geometry"
                        )
                        self._layout_inferred = not mask_matched
                        self._parking_tracker = ParkingValidationTracker(
                            fps=self._processing_fps,
                            initial_check_grace=True,
                            layout_inferred=self._layout_inferred,
                        )
                    self._layout_calibrated = True
            if self._layout_calibrated:
                self._slot_occupancy = self._occupancy_tracker.update(
                    frame, self._slot_polygons
                )
            annotated, validated = annotate_frame(
                raw_frame,
                detections,
                polygons=self._slot_polygons,
                tracker=self._parking_tracker if self._layout_calibrated else None,
                slot_occupancy=(
                    self._slot_occupancy
                    if self._occupancy_tracker.model is not None
                    else None
                ),
                compact=True,
            )
        except Exception as exc:
            with self._lock:
                self._last_error = str(exc)
                self._current_count = 0
            return frame.copy()

        with self._lock:
            self._frame_count += 1
            self._current_count = len(validated)
            self._current_vehicles = list(validated)
            self._last_error = None
            for detection in validated:
                track_id = detection.get("track_id")
                if track_id is not None:
                    self._unique_vehicles[int(track_id)] = detection
            new_violations = [
                item for item in validated
                if item.get("validation") == "Wrongly Parked"
                and item.get("track_id") is not None
                and (int(item["track_id"]), item.get("slot_id")) not in self._recorded_violations
            ]
            self._recorded_violations.update(
                (int(item["track_id"]), item.get("slot_id")) for item in new_violations
            )
        if new_violations:
            try:
                database.save_detection_events(self.source_key, new_violations)
            except Exception as exc:
                with self._lock:
                    self._last_error = f"Could not save parking violation event: {exc}"
        self._record_frame(annotated)
        return annotated

    def _record_frame(self, frame: np.ndarray) -> None:
        if self.recording_path is None or self._recording_error is not None:
            return
        try:
            height, width = frame.shape[:2]
            if self._recording_size is None:
                self._recording_size = (width, height)
                output_size = (width + width % 2, height + height % 2)
                self.recording_path.parent.mkdir(parents=True, exist_ok=True)
                self._recording_encoder = imageio_ffmpeg.write_frames(
                    str(self._recording_temp_path),
                    output_size,
                    fps=self._recording_fps,
                    codec="libx264",
                    pix_fmt_in="rgb24",
                    pix_fmt_out="yuv420p",
                    macro_block_size=1,
                    output_params=["-movflags", "+faststart"],
                )
                self._recording_encoder.send(None)
            target_width, target_height = self._recording_size
            if (width, height) != (target_width, target_height):
                frame = cv2.resize(frame, (target_width, target_height), interpolation=cv2.INTER_AREA)
            if target_width % 2 or target_height % 2:
                frame = cv2.copyMakeBorder(
                    frame, 0, target_height % 2, 0, target_width % 2,
                    cv2.BORDER_CONSTANT, value=(0, 0, 0),
                )
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self._recording_encoder.send(np.ascontiguousarray(rgb).tobytes())
            self.recorded_frames += 1
        except Exception as exc:
            self._recording_error = f"Could not record annotated webcam video: {exc}"
            if self._recording_encoder is not None:
                try:
                    self._recording_encoder.close()
                except Exception:
                    pass
                self._recording_encoder = None
            if self._recording_temp_path is not None:
                self._recording_temp_path.unlink(missing_ok=True)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            vehicles = list(self._unique_vehicles.values())
            counts: dict[str, int] = {}
            for vehicle in vehicles:
                vehicle_type = vehicle["vehicle_type"]
                counts[vehicle_type] = counts.get(vehicle_type, 0) + 1
            parking_summary = self._parking_tracker.summary()
            active_track_ids = {
                int(track_id)
                for track_id, state in self._parking_tracker.tracks.items()
                if self._parking_tracker.frame_number - state.get("last_seen", 0)
                <= self._parking_tracker.lost_grace_frames
            }
            active_track_ids.update(
                int(vehicle["track_id"])
                for vehicle in self._current_vehicles
                if vehicle.get("track_id") is not None
            )
            active_vehicles = [
                vehicle for vehicle in vehicles
                if vehicle.get("track_id") is not None
                and int(vehicle["track_id"]) in active_track_ids
            ]
            if self._occupancy_tracker.model is not None:
                classifier_summary = self._occupancy_tracker.summary(self._slot_polygons)
                merged = {}
                for slot_id, classifier_status in classifier_summary["slots"].items():
                    vehicle_status = self._parking_tracker.slot_states.get(slot_id, {}).get("status")
                    occupied = (
                        classifier_status == "OCCUPIED"
                        or vehicle_status in {"CORRECTLY PARKED", "WRONGLY PARKED"}
                    )
                    merged[slot_id] = {
                        "status": "OCCUPIED" if occupied else "VACANT",
                        "source": "classifier + stationary vehicle",
                    }
                parking_summary.update(
                    total_slots=len(merged),
                    occupied_slots=sum(v["status"] == "OCCUPIED" for v in merged.values()),
                    vacant_slots=sum(v["status"] == "VACANT" for v in merged.values()),
                    occupancy_percent=round(
                        100.0 * sum(v["status"] == "OCCUPIED" for v in merged.values())
                        / len(merged), 1
                    ) if merged else 0.0,
                    slots=merged,
                    classifier_available=True,
                )
            else:
                parking_summary["classifier_available"] = False
                parking_summary["classifier_error"] = self._occupancy_tracker.error
            return {
                "current_count": self._current_count,
                "current_vehicles": list(self._current_vehicles),
                "frame_count": self._frame_count,
                "unique_vehicles": vehicles,
                "active_vehicles": active_vehicles,
                "active_tracking_ids": len(active_vehicles),
                "class_counts": counts,
                "parking_summary": parking_summary,
                "layout_source": self._layout_source,
                "layout_calibrated": self._layout_calibrated,
                "layout_inferred": self._layout_inferred,
                "booking_layout": self._booking_layout,
                "error": self._last_error,
                "recording_error": self._recording_error,
                "recorded_frames": self.recorded_frames,
                "processing_fps": round(self._processing_fps, 2),
            }

    def stop(self) -> None:
        with self._process_lock:
            with self._lock:
                if self._stopped:
                    return
                self._stopped = True
            if self._recording_encoder is not None:
                try:
                    self._recording_encoder.close()
                    if self._recording_temp_path and self._recording_temp_path.is_file():
                        check = cv2.VideoCapture(str(self._recording_temp_path))
                        try:
                            playable, _ = check.read()
                        finally:
                            check.release()
                        if playable:
                            self._recording_temp_path.replace(self.recording_path)
                        else:
                            self._recording_temp_path.unlink(missing_ok=True)
                            self._recording_error = "The webcam recording did not contain a readable frame."
                except Exception as exc:
                    self._recording_error = f"Could not finalize webcam video: {exc}"
                    if self._recording_temp_path is not None:
                        self._recording_temp_path.unlink(missing_ok=True)
                finally:
                    self._recording_encoder = None
            reset_tracker()


def _render_live_stats(stats: dict[str, Any]) -> None:
    parking = stats["parking_summary"]
    if not stats["layout_calibrated"]:
        st.info("Calibrating parking slots for this camera…")
    elif stats.get("layout_inferred"):
        st.warning("This camera’s slot layout could not be verified; parking classifications remain unconfirmed.")
    elif parking["total_slots"] == 0:
        st.warning(
            "No reliable parking-slot boundaries were detected. Vehicle tracking is live; "
            "slot occupancy is unavailable until visible markings can be calibrated."
        )
    current = stats.get("current_vehicles", [])
    metrics = st.columns(6)
    metrics[0].metric("Total Parking Slots", parking["total_slots"])
    metrics[1].metric("Occupied Slots", parking["occupied_slots"])
    metrics[2].metric("Vacant Slots", parking["vacant_slots"])
    occupancy = parking.get("occupancy_percent")
    metrics[3].metric("Occupancy", f"{occupancy:.1f}%" if isinstance(occupancy, (int, float)) else "Pending")
    metrics[4].metric("Vehicles Currently Detected", stats["current_count"])
    metrics[5].metric("Active Tracking IDs", stats["active_tracking_ids"])
    movement = st.columns(2)
    movement[0].metric("Moving Vehicles", sum(item.get("moving") is True for item in current))
    movement[1].metric("Stationary Vehicles", sum(item.get("stationary") is True for item in current))
    st.caption("Current-frame vehicle classes")
    class_counts = {name: 0 for name in ("Car", "Bus", "Bike (Motorcycle)", "Truck")}
    source_to_label = {
        "car": "Car", "bus": "Bus", "motorcycle": "Bike (Motorcycle)",
        "bike": "Bike (Motorcycle)", "truck": "Truck",
    }
    for item in current:
        label = source_to_label.get(str(item.get("vehicle_type") or "").casefold())
        if label in class_counts:
            class_counts[label] += 1
    class_columns = st.columns(4)
    for column, (class_name, count) in zip(class_columns, class_counts.items()):
        column.metric(class_name, count)


def render_live_webcam(
    *,
    show_heading: bool = True,
    stream_key: str = "parkai-live-vehicle-detection",
    source_mode: str | None = None,
) -> None:
    del stream_key  # retained for callers from older app versions
    if show_heading:
        st.title("Live Webcam Monitoring")
        st.caption("Run real-time frame-by-frame vehicle and parking-slot analysis from the webcam.")

    # Upload processing is rendered by app.py in the adjacent Upload Video Mode,
    # so this renderer owns only the webcam workflow.
    del source_mode

    st.subheader("Webcam Mode")
    st.caption("Each refresh processes the latest camera frame and updates current vehicle and slot status.")

    owner = st.session_state.setdefault("parkai_camera_owner", uuid4().hex)
    active = bool(st.session_state.get("parkai_live_active", False))
    controls = st.columns(2)
    start_clicked = controls[0].button("Start Camera", disabled=active, type="primary")
    stop_clicked = controls[1].button("Stop Camera", disabled=not active)

    if stop_clicked:
        stop_live_webcam(owner)
        st.success("Webcam stopped and released.")
        st.rerun()
    if start_clicked:
        try:
            _camera_manager.start(owner, device_index=0)
            st.session_state["parkai_live_active"] = True
            st.session_state.pop("parkai_live_recording_path", None)
            st.session_state.pop("parkai_live_recording_error", None)
            recording_path = UPLOADS_DIR / f"webcam_{uuid4().hex}_annotated.mp4"
            st.session_state["parkai_live_processor"] = LiveVehicleFrameProcessor(
                recording_path=recording_path,
                recording_fps=float(VIDEO_PREVIEW_FPS),
            )
            st.rerun()
        except Exception as exc:
            st.session_state["parkai_live_active"] = False
            st.error(f"Could not start webcam: {exc}")
            return

    if not active:
        st.info("Camera stopped. Select Start Camera to begin live detection.")
        cleanup_error = st.session_state.get("parkai_live_cleanup_error")
        if cleanup_error:
            st.warning(cleanup_error)
        completed_video = st.session_state.get("parkai_live_recording_path")
        if completed_video and Path(completed_video).is_file():
            st.subheader("Annotated webcam recording")
            st.video(completed_video)
            st.download_button(
                "Download Annotated Video",
                data=Path(completed_video).read_bytes(),
                file_name=Path(completed_video).name,
                mime="video/mp4",
                key="download_live_webcam_recording",
            )
            st.caption(
                f"Saved {st.session_state.get('parkai_live_recorded_frames', 0)} processed frames."
            )
        recording_error = st.session_state.get("parkai_live_recording_error")
        if recording_error:
            st.warning(recording_error)
        return

    processor = st.session_state.get("parkai_live_processor")
    if processor is None:
        processor = LiveVehicleFrameProcessor(
            recording_path=UPLOADS_DIR / f"webcam_{uuid4().hex}_annotated.mp4",
            recording_fps=float(VIDEO_PREVIEW_FPS),
        )
        st.session_state["parkai_live_processor"] = processor
    preview = st.empty()
    try:
        frame = _camera_manager.read(owner)
        annotated = processor.process(frame)
        preview.image(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            caption="Live annotated webcam feed",
            use_container_width=True,
        )
        stats = processor.snapshot()
        st.caption(
            "Detection / tracking status: error" if stats["error"]
            else f"Detection / tracking active · processed frame {stats['frame_count']}"
        )
        if stats["error"]:
            st.error(f"Live detection failed: {stats['error']}")
        if stats.get("recording_error"):
            st.warning(stats["recording_error"])
        _render_live_stats(stats)
        st.session_state["last_detection"] = stats["unique_vehicles"]
        database.save_slot_observations(
            stats["parking_summary"].get("slots", {}), source_key="live-webcam"
        )
        st_autorefresh(interval=200, key="parkai-opencv-webcam-refresh")
    except Exception as exc:
        stop_live_webcam(owner)
        st.error(f"Live webcam stopped: {exc}")
