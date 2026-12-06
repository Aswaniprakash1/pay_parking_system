"""Session-persistent background job state for Streamlit video analysis."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

import numpy as np

LOGGER = logging.getLogger(__name__)
Worker = Callable[["VideoAnalysisJob"], dict[str, Any]]


class VideoAnalysisJob:
    """Run one uploaded-video analysis without blocking Streamlit's UI thread."""

    def __init__(self, digest: str, expected_frames: int, fps: float):
        self.digest = digest
        self.expected_frames = max(0, int(expected_frames))
        self.source_fps = float(fps) if fps and fps > 0 else 30.0
        self.stop_event = threading.Event()
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._started_at: float | None = None
        self._last_update_at: float | None = None
        self._last_update_frame = 0
        self.status = "queued"
        self.phase = "Waiting to start"
        self.frame_number = 0
        self.total_frames = self.expected_frames
        self.processed_fps = 0.0
        self.current_vehicles = 0
        self.unique_vehicles = 0
        self.occupied_slots = 0
        self.total_slots = 0
        self.moving_vehicles = 0
        self.stationary_vehicles = 0
        self.correctly_parked = 0
        self.wrongly_parked = 0
        self.assessing_vehicles = 0
        self.wrong_parking_alerts: list[dict[str, Any]] = []
        self.current_vehicle_rows: list[dict[str, Any]] = []
        self.slot_statuses: dict[str, str] = {}
        self.preview_frame: np.ndarray | None = None
        self.result: dict[str, Any] | None = None
        self.error: str | None = None

    def start(self, worker: Worker) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self.status = "running"
            self.phase = "Preparing video analysis"
            self._started_at = time.monotonic()
            self._last_update_at = self._started_at
            self._thread = threading.Thread(
                target=self._run,
                args=(worker,),
                name=f"parking-video-{self.digest[:8]}",
                daemon=True,
            )
            self._thread.start()

    def _run(self, worker: Worker) -> None:
        try:
            result = worker(self)
            analysis_result = result.get("result")
            if not isinstance(analysis_result, dict) or not any(
                key in analysis_result for key in ("complete", "cancelled")
            ):
                analysis_result = result
            with self._lock:
                self.result = result
                if analysis_result.get("cancelled"):
                    self.status = "cancelled"
                    self.phase = "Stopped by user"
                elif analysis_result.get("complete"):
                    self.status = "completed"
                    self.phase = "Analysis complete"
                else:
                    self.status = "incomplete"
                    self.phase = "Video ended before all reported frames were decoded"
        except Exception as exc:
            LOGGER.exception("Uploaded video analysis failed for %s", self.digest)
            with self._lock:
                self.error = str(exc)
                self.status = "error"
                self.phase = "Analysis failed"

    def request_stop(self) -> None:
        self.stop_event.set()
        with self._lock:
            if self.status == "running":
                self.status = "stopping"
                self.phase = "Stopping after the current frame"

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self.phase = str(phase)

    def update_progress(
        self,
        frame_number: int,
        total_frames: int,
        current_vehicles: int,
        unique_vehicles: int,
        occupied_slots: int,
        total_slots: int,
        moving_vehicles: int = 0,
        stationary_vehicles: int = 0,
        correctly_parked: int = 0,
        wrongly_parked: int = 0,
        wrong_parking_alerts: list[dict[str, Any]] | None = None,
        assessing_vehicles: int = 0,
        vehicle_rows: list[dict[str, Any]] | None = None,
        slot_statuses: dict[str, str] | None = None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self.frame_number = int(frame_number)
            self.total_frames = int(total_frames or self.expected_frames)
            self.current_vehicles = int(current_vehicles)
            self.unique_vehicles = int(unique_vehicles)
            self.occupied_slots = int(occupied_slots)
            self.total_slots = int(total_slots)
            self.moving_vehicles = int(moving_vehicles)
            self.stationary_vehicles = int(stationary_vehicles)
            self.correctly_parked = int(correctly_parked)
            self.wrongly_parked = int(wrongly_parked)
            self.assessing_vehicles = int(assessing_vehicles)
            self.wrong_parking_alerts = list(wrong_parking_alerts or [])
            self.current_vehicle_rows = [dict(row) for row in (vehicle_rows or [])]
            self.slot_statuses = {
                str(slot_id): str(status)
                for slot_id, status in (slot_statuses or {}).items()
            }
            if self._last_update_at is not None and now > self._last_update_at:
                elapsed = now - self._last_update_at
                self.processed_fps = max(0.0, (self.frame_number - self._last_update_frame) / elapsed)
            self._last_update_at = now
            self._last_update_frame = self.frame_number

    def update_preview(self, frame: np.ndarray) -> None:
        with self._lock:
            self.preview_frame = frame.copy()

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            elapsed = max(0.0, now - self._started_at) if self._started_at is not None else 0.0
            expected = self.total_frames or self.expected_frames
            return {
                "digest": self.digest,
                "status": self.status,
                "phase": self.phase,
                "frame_number": self.frame_number,
                "total_frames": expected,
                "progress": min(1.0, self.frame_number / expected) if expected else 0.0,
                "processed_fps": self.processed_fps,
                "elapsed_seconds": elapsed,
                "current_vehicles": self.current_vehicles,
                "unique_vehicles": self.unique_vehicles,
                "occupied_slots": self.occupied_slots,
                "total_slots": self.total_slots,
                "moving_vehicles": self.moving_vehicles,
                "stationary_vehicles": self.stationary_vehicles,
                "correctly_parked": self.correctly_parked,
                "wrongly_parked": self.wrongly_parked,
                "assessing_vehicles": self.assessing_vehicles,
                "wrong_parking_alerts": list(self.wrong_parking_alerts),
                "current_vehicle_rows": [dict(row) for row in self.current_vehicle_rows],
                "slot_statuses": dict(self.slot_statuses),
                "preview_frame": self.preview_frame,
                "result": self.result,
                "error": self.error,
            }
