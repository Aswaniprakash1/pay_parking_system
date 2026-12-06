"""Uploaded-video analysis pipeline, independent of Streamlit rendering."""

from __future__ import annotations

import logging
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from modules.parking_occupancy import ParkingOccupancySmoother
from modules.parking_validation import ParkingValidationTracker, video_validation_layouts
from modules.database import database
from modules.vehicle_tracking import get_model, process_video_file
from modules.vehicle_visualization import annotate_frame
from modules.video_analysis_job import VideoAnalysisJob

LOGGER = logging.getLogger(__name__)


def analyze_uploaded_video(
    source_path: Path,
    destination_path: Path,
    digest: str,
    frame_skip: int,
    inference_width: int,
    preview_every_n_frames: int,
    job: VideoAnalysisJob,
    use_configured_layout: bool = False,
) -> dict[str, Any]:
    """Run slot and vehicle analysis without touching Streamlit APIs."""
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open uploaded video: {source_path.name}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    job.set_phase("Preparing parking layout and camera scenes")
    first_ok, first_frame = capture.read()
    if first_ok and first_frame is not None:
        # Show the uploaded source immediately while the alignment check runs;
        # the live processed preview replaces it as soon as frame 1 is analyzed.
        job.update_preview(first_frame)
    capture.release()
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Video metadata has invalid dimensions: {width}x{height}.")
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    # Load the detector before frame processing so setup errors are reported
    # once, with the active interpreter, instead of repeating until the frame
    # error threshold is reached.
    job.set_phase("Loading vehicle detector")
    try:
        get_model()
    except Exception as exc:
        raise RuntimeError(f"Vehicle detector setup failed before frame processing: {exc}") from exc

    job.set_phase("Checking parking layout and camera scenes")
    scene_layouts = video_validation_layouts(
        source_path,
        width,
        height,
        use_configured_layout=use_configured_layout,
    )
    if not scene_layouts:
        scene_layouts = [{
            "start_frame": 0,
            "slots": [],
            "source": "not detected",
            "inferred": True,
        }]
    active_layout = dict(scene_layouts[0])
    parking_state = ParkingValidationTracker(
        fps=fps,
        initial_check_grace=True,
        require_assignment=False,
        layout_inferred=bool(active_layout.get("inferred", True)),
    )
    occupancy_trackers = [ParkingOccupancySmoother(fps=fps) for _ in scene_layouts]
    active_layout["index"] = 0
    latest_slot_occupancy: dict[str, str] = {}
    seen_track_ids: set[int] = set()
    recorded_violations: set[tuple[int, str | None, str | None]] = set()
    last_persisted_states: dict[str, str] = {}
    last_observation_write = 0.0
    # Only the supplied full-size camera view has been geometrically verified
    # against the 396 configured PARK-* polygons. Other uploads must not
    # overwrite facility occupancy using unrelated or cropped coordinates.
    persist_to_facility = (
        width == 1920 and height == 1080
        and len(active_layout["slots"]) == 396
        and "mask_1920_1080.png" in str(active_layout.get("source", ""))
    )
    if persist_to_facility:
        try:
            saved_states = database.slot_observations(max_age_minutes=2)
            last_persisted_states = {
                slot_id: "OCCUPIED" if row.get("status") == "OCCUPIED" else "AVAILABLE"
                for slot_id, row in saved_states.items()
                if row.get("status") in {"OCCUPIED", "VACANT"}
            }
        except Exception:
            # A read failure must not stop video analysis; the first confirmed
            # frame state will be persisted after it is successfully classified.
            LOGGER.exception("Could not load recent slot states before video analysis")

    scene_boundaries = [int(scene["start_frame"]) for scene in scene_layouts[1:]]

    def switch_video_scene(frame_number: int, frame: np.ndarray) -> None:
        del frame
        scene_index = max(
            index for index, scene in enumerate(scene_layouts)
            if int(scene["start_frame"]) < frame_number
        )
        active_layout.update(scene_layouts[scene_index])
        active_layout["index"] = scene_index
        parking_state.reset_for_scene()
    def annotate_uploaded_frame(frame: np.ndarray, detections: list[dict[str, Any]]):
        occupancy_tracker = occupancy_trackers[int(active_layout.get("index", 0))]
        validated = parking_state.update(
            detections,
            active_layout["slots"],
            frame.shape,
        )
        moving_slot_ids = {
            item["slot_id"]
            for item in validated
            if item.get("moving") is True and item.get("slot_id") is not None
        }
        slot_occupancy = (
            occupancy_tracker.update(
                frame,
                active_layout["slots"],
                moving_slot_ids=moving_slot_ids,
            )
            if occupancy_tracker.model is not None else None
        )
        if slot_occupancy is not None:
            latest_slot_occupancy.clear()
            latest_slot_occupancy.update(slot_occupancy)
        annotated, validated = annotate_frame(
            frame,
            validated,
            polygons=active_layout["slots"],
            tracker=parking_state,
            slot_occupancy=slot_occupancy,
            compact=True,
            validated_detections=validated,
        )
        return annotated, validated

    def publish_preview(
        frame_number: int,
        total_frames: int,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
    ) -> None:
        del frame_number, total_frames, detections
        job.update_preview(frame)

    def publish_progress(
        frame_number: int,
        total_frames: int,
        source_fps: float,
        total_detections: int,
        detections: list[dict[str, Any]],
    ) -> None:
        nonlocal last_persisted_states, last_observation_write
        del source_fps, total_detections
        for item in detections:
            if item.get("track_id") is not None:
                seen_track_ids.add(int(item["track_id"]))
        slot_statuses = {
            slot["slot_id"]: (
                "OCCUPIED"
                if latest_slot_occupancy.get(slot["slot_id"]) == "OCCUPIED"
                or parking_state.slot_states.get(slot["slot_id"], {}).get("status")
                in {"CORRECTLY PARKED", "WRONGLY PARKED"}
                else "AVAILABLE"
                if latest_slot_occupancy.get(slot["slot_id"]) == "VACANT"
                else "PENDING"
            )
            for slot in active_layout["slots"]
        }
        if persist_to_facility:
            confirmed = {}
            tracker = occupancy_trackers[int(active_layout.get("index", 0))]
            for slot_id, status in slot_statuses.items():
                if status not in {"OCCUPIED", "AVAILABLE"}:
                    continue
                votes = tracker.history.get(slot_id, ())
                classifier_confidence = (
                    max(sum(votes), len(votes) - sum(votes)) / len(votes)
                    if votes else 0.0
                )
                confirmed[slot_id] = {
                    "status": "OCCUPIED" if status == "OCCUPIED" else "VACANT",
                    "confidence": classifier_confidence,
                }
            comparable = {slot_id: value["status"] for slot_id, value in confirmed.items()}
            now_monotonic = time.monotonic()
            if comparable and (
                comparable != last_persisted_states
                or now_monotonic - last_observation_write >= 20.0
            ):
                try:
                    database.save_slot_observations(confirmed, f"uploaded-video:{digest}")
                    last_persisted_states = comparable
                    last_observation_write = now_monotonic
                except Exception:
                    LOGGER.exception("Could not persist verified video occupancy for %s", digest)
        occupied_slot_ids = {
            slot_id for slot_id, status in slot_statuses.items()
            if status == "OCCUPIED"
        }
        job.update_progress(
            frame_number,
            total_frames or reported_frames,
            len(detections),
            len(seen_track_ids),
            len(occupied_slot_ids),
            len(active_layout["slots"]),
            sum(item.get("moving") is True for item in detections),
            sum(item.get("stationary") is True for item in detections),
            sum(item.get("validation") == "Correctly Parked" for item in detections),
            sum(item.get("validation") in {"Wrongly Parked", "Expired Parking", "Unassigned Vehicle"} for item in detections),
            [
                {
                    "track_id": item.get("track_id"),
                    "box": item.get("box"),
                    "reason": item.get("reason_code") or "Confirmed outside valid parking geometry",
                    "slot_id": item.get("slot_id"),
                }
                for item in detections
                if item.get("validation") == "Wrongly Parked"
            ],
            sum(item.get("moving") is None for item in detections),
            detections,
            slot_statuses,
        )
        newly_wrong = []
        for item in detections:
            if item.get("validation") != "Wrongly Parked" or item.get("track_id") is None:
                continue
            violation = (int(item["track_id"]), item.get("validation"), item.get("slot_id"))
            if violation not in recorded_violations:
                recorded_violations.add(violation)
                newly_wrong.append(item)
        if newly_wrong:
            try:
                database.save_detection_events(digest, newly_wrong)
            except Exception:
                LOGGER.exception("Could not persist confirmed wrong-parking events for %s", digest)

    job.set_phase("Running vehicle and parking-slot analysis")
    result = process_video_file(
        source_path,
        destination_path,
        annotate_uploaded_frame,
        on_frame=publish_preview,
        preview_every_n_frames=preview_every_n_frames,
        scene_boundaries=scene_boundaries,
        on_scene_change=switch_video_scene,
        frame_skip=frame_skip,
        inference_width=inference_width,
        stop_event=job.stop_event,
        on_progress=publish_progress,
    )

    parking_summary = parking_state.summary()
    active_occupancy_tracker = occupancy_trackers[int(active_layout.get("index", 0))]
    if active_occupancy_tracker.model is not None:
        classifier_summary = active_occupancy_tracker.summary(active_layout["slots"])
        final_states = {}
        for slot_id, classifier_status in classifier_summary["slots"].items():
            vehicle_status = parking_state.slot_states.get(slot_id, {}).get("status")
            occupied = classifier_status == "OCCUPIED" or vehicle_status in {
                "CORRECTLY PARKED", "WRONGLY PARKED"
            }
            final_states[slot_id] = {
                "status": (
                    "OCCUPIED" if occupied
                    else "AVAILABLE" if classifier_status == "VACANT"
                    else "PENDING"
                ),
                "source": "classifier + stationary vehicle",
            }
        known_slots = sum(state["status"] != "PENDING" for state in final_states.values())
        parking_summary.update(
            total_slots=classifier_summary["total_slots"],
            occupied_slots=sum(state["status"] == "OCCUPIED" for state in final_states.values()),
            vacant_slots=sum(state["status"] == "AVAILABLE" for state in final_states.values()),
            occupancy_percent=round(
                100.0 * sum(state["status"] == "OCCUPIED" for state in final_states.values())
                / len(final_states),
                1,
            ) if final_states and known_slots == len(final_states) else None,
            slots=final_states,
            classifier_available=True,
        )
    else:
        stable_states = {
            slot["slot_id"]: (
                "OCCUPIED"
                if parking_state.slot_states.get(slot["slot_id"], {}).get("status")
                in {"CORRECTLY PARKED", "WRONGLY PARKED"}
                else "PENDING"
            )
            for slot in active_layout["slots"]
        }
        occupied = sum(value == "OCCUPIED" for value in stable_states.values())
        vacant = sum(value == "AVAILABLE" for value in stable_states.values())
        parking_summary.update(
            total_slots=len(active_layout["slots"]),
            occupied_slots=occupied,
            vacant_slots=vacant,
            occupancy_percent=100.0 * occupied / len(active_layout["slots"])
            if active_layout["slots"] and occupied + vacant == len(active_layout["slots"]) else None,
            slots={slot_id: {"status": status} for slot_id, status in stable_states.items()},
            classifier_available=False,
            classifier_error=active_occupancy_tracker.error,
        )
    parking_summary["layout_source"] = active_layout["source"]
    parking_summary["camera_scenes"] = len(scene_layouts)
    parking_summary["stationary_seconds"] = parking_state.stationary_frames / parking_state.fps
    if persist_to_facility:
        active_occupancy_tracker = occupancy_trackers[int(active_layout.get("index", 0))]
        final_observations = {
            slot_id: {
                "status": "OCCUPIED" if state["status"] == "OCCUPIED" else "VACANT",
                "confidence": (
                    max(
                        sum(active_occupancy_tracker.history.get(slot_id, ())),
                        len(active_occupancy_tracker.history.get(slot_id, ()))
                        - sum(active_occupancy_tracker.history.get(slot_id, ())),
                    ) / len(active_occupancy_tracker.history[slot_id])
                    if active_occupancy_tracker.history.get(slot_id) else 0.0
                ),
            }
            for slot_id, state in parking_summary.get("slots", {}).items()
            if state["status"] in {"OCCUPIED", "AVAILABLE"}
        }
        if final_observations:
            try:
                database.save_slot_observations(final_observations, f"uploaded-video:{digest}")
            except Exception:
                LOGGER.exception("Could not persist final video occupancy for %s", digest)
    LOGGER.info(
        "Video analysis finished: %s frames processed, %s/%s reported, %s frame errors, cancelled=%s",
        result["frame_count"],
        result["frame_count"],
        result["reported_frame_count"],
        result["frame_errors"],
        result["cancelled"],
    )
    return {
        "result": result,
        "parking_summary": parking_summary,
        "layout_source": active_layout["source"],
    }

