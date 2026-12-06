"""Video-layout detection and temporal vehicle-to-slot validation."""

import json
from collections import deque
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import (
    PARKING_SLOT_MIN_CONTACT_OVERLAP,
    PARKING_SLOT_OVERLAP_TOLERANCE,
    PARKING_SLOT_TOLERANCE,
    SLOTS_CONFIG_PATH,
)
from modules.database import ParkingDatabase, database
from modules.parking_line_detection import (
    detect_parking_slots_from_video,
    detect_video_scene_boundaries,
)
from modules.parking_occupancy import reference_mask_video_layout
from utils.helpers import now_local, parse_datetime

PARKING_STATIONARY_SECONDS = 2.0
TRACK_LOST_GRACE_SECONDS = 1.0
MOVEMENT_THRESHOLD_PX_PER_SECOND = 6.0


def load_slot_polygons(width: int, height: int) -> list[dict[str, Any]]:
    """Load configured slot geometry for booking and QR management features."""
    with SLOTS_CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)
    output = []
    for slot in config["slots"]:
        points = np.asarray(slot["polygon"], dtype=np.float32)
        if config.get("coordinates_normalized", False):
            points[:, 0] *= width
            points[:, 1] *= height
        output.append(
            {
                "slot_id": slot["slot_id"],
                "compatible_vehicle_type": slot["compatible_vehicle_type"],
                "points": np.rint(points).astype(np.int32),
            }
        )
    return output


def video_slot_polygons(
    source: str | Path, width: int, height: int
) -> tuple[list[dict[str, Any]], str]:
    """Use an aligned supplied mask, then infer from the uploaded video itself."""
    reference_slots, reference_source, _ = reference_mask_video_layout(
        source, width, height
    )
    if reference_slots:
        return reference_slots, reference_source
    path = Path(source).resolve()
    try:
        modified_ns = path.stat().st_mtime_ns
        detected = _detect_video_slots_cached(
            str(path), modified_ns, width, height
        )
    except OSError:
        detected = ()
    if detected:
        return [dict(slot, points=slot["points"].copy()) for slot in detected], "video"
    return [], "not detected"


def video_validation_layout(
    source: str | Path,
    width: int,
    height: int,
    use_configured_layout: bool = True,
) -> tuple[list[dict[str, Any]], str, bool]:
    """Choose the facility bay map or inferred video geometry for validation.

    Configured geometry keeps camera results linked to the bay IDs used by
    QR bookings. Inferred polygons remain available for unrelated uploads,
    but are marked as inferred so they cannot create unsupported violations.
    """
    if use_configured_layout:
        try:
            configured = load_slot_polygons(width, height)
        except (OSError, KeyError, ValueError, json.JSONDecodeError):
            configured = []
        if configured:
            return configured, "configured facility", False
    slots, source_name = video_slot_polygons(source, width, height)
    return slots, source_name, True


def video_validation_layouts(
    source: str | Path,
    width: int,
    height: int,
    use_configured_layout: bool = False,
) -> list[dict[str, Any]]:
    """Return one independently calibrated slot map for each camera scene."""
    if use_configured_layout:
        slots, source_name, inferred = video_validation_layout(
            source, width, height, use_configured_layout=True
        )
        return [{
            "start_frame": 0,
            "slots": slots,
            "source": source_name,
            "inferred": inferred,
        }]

    path = Path(source).resolve()
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        return [{"start_frame": 0, "slots": [], "source": "not detected", "inferred": True}]
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    capture.release()
    try:
        modified_ns = path.stat().st_mtime_ns
    except OSError:
        modified_ns = 0

    starts = detect_video_scene_boundaries(path)
    starts = sorted(set([0, *(start for start in starts if 0 < start < total_frames)]))
    layouts = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else total_frames
        slots, source_name, alignment_score = reference_mask_video_layout(
            path, width, height, start_frame=start, end_frame=end
        )
        if not slots:
            slots = list(_detect_video_segment_slots_cached(
                str(path), modified_ns, width, height, start, end
            ))
            source_name = "video" if slots else "not detected"
        layouts.append({
            "start_frame": start,
            "slots": [dict(slot, points=slot["points"].copy()) for slot in slots],
            "source": source_name,
            "mask_alignment_score": alignment_score,
            "inferred": True,
        })
    return layouts or [{"start_frame": 0, "slots": [], "source": "not detected", "inferred": True}]


@lru_cache(maxsize=8)
def _detect_video_slots_cached(
    source: str, modified_ns: int, width: int, height: int
) -> tuple[dict[str, Any], ...]:
    del modified_ns
    slots = detect_parking_slots_from_video(source, width, height)
    if slots:
        return tuple(slots)
    return ()


@lru_cache(maxsize=16)
def _detect_video_segment_slots_cached(
    source: str,
    modified_ns: int,
    width: int,
    height: int,
    start_frame: int,
    end_frame: int,
) -> tuple[dict[str, Any], ...]:
    del modified_ns
    slots = detect_parking_slots_from_video(
        source, width, height, start_frame=start_frame, end_frame=end_frame
    )
    return tuple(slots)


def _detect_stalls_from_frames(frames: list[np.ndarray]) -> list[dict[str, Any]]:
    """Detect line-bounded spaces in frames (kept for existing callers)."""
    from modules.parking_line_detection import ParkingLineDetector

    detector = ParkingLineDetector(slot_id_prefix="VIDEO-")
    return detector.detect_slots_from_frames(frames)


def _match_detections_to_slots(
    detections: list[dict[str, Any]],
    polygons: list[dict[str, Any]],
) -> dict[int, tuple[int, float, float, bool, bool]]:
    """Match each vehicle to one bay using its ground-contact area.

    A detector's full box includes bodywork projected above the pavement. The
    bottom-center and lower quarter of the box therefore drive bay matching;
    a configurable polygon-distance tolerance handles line thickness and
    small detector jitter.
    """
    candidates: list[tuple[float, int, int, float, float, bool, bool]] = []
    tolerance_fraction = float(np.clip(PARKING_SLOT_TOLERANCE, 0.0, 0.25))
    overlap_tolerance = float(np.clip(PARKING_SLOT_OVERLAP_TOLERANCE, 0.0, 1.0))
    min_contact_overlap = float(np.clip(PARKING_SLOT_MIN_CONTACT_OVERLAP, 0.0, 1.0))
    for detection_index, detection in enumerate(detections):
        x1, y1, x2, y2 = map(float, detection["box"])
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        if box_area <= 0:
            continue
        box = np.asarray(
            [[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32
        )
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        box_bottom_center = ((x1 + x2) / 2, y2)
        contact_width = max(1.0, (x2 - x1) * 0.25)
        contact_height = max(1.0, (y2 - y1) * 0.12)
        contact_box = np.asarray(
            [
                [box_bottom_center[0] - contact_width / 2, y2 - contact_height],
                [box_bottom_center[0] + contact_width / 2, y2 - contact_height],
                [box_bottom_center[0] + contact_width / 2, y2],
                [box_bottom_center[0] - contact_width / 2, y2],
            ],
            dtype=np.float32,
        )
        contact_area = contact_width * contact_height
        slot_metrics: list[tuple[int, float, float, float, float, bool]] = []
        all_contact_overlaps: list[tuple[int, float]] = []
        for slot_index, slot in enumerate(polygons):
            points = np.asarray(slot["points"], dtype=np.float32)
            slot_area = max(abs(cv2.contourArea(points)), 1.0)
            try:
                intersection, _ = cv2.intersectConvexConvex(box, points)
                contact_intersection, _ = cv2.intersectConvexConvex(
                    contact_box, points
                )
            except cv2.error:
                intersection = 0.0
                contact_intersection = 0.0
            overlap_box = float(intersection) / box_area
            overlap_slot = float(intersection) / slot_area
            contact_overlap = float(contact_intersection) / max(contact_area, 1.0)
            all_contact_overlaps.append((slot_index, contact_overlap))
            center_inside = cv2.pointPolygonTest(
                points, (float(center[0]), float(center[1])), False
            ) >= 0
            bottom_distance = cv2.pointPolygonTest(
                points,
                (float(box_bottom_center[0]), float(box_bottom_center[1])),
                True,
            )
            tolerance_px = max(2.0, float(np.sqrt(slot_area)) * tolerance_fraction)
            ground_contact_inside = bottom_distance >= -tolerance_px
            aligned = (
                ground_contact_inside or contact_overlap >= min_contact_overlap
            )
            if not aligned:
                continue

            point_score = float(
                np.clip(
                    (bottom_distance + tolerance_px) / max(tolerance_px, 1.0),
                    0.0,
                    1.0,
                )
            )
            score = (
                0.20 * point_score
                + 0.65 * contact_overlap
                + 0.15 * overlap_box
            )
            slot_metrics.append(
                (slot_index, score, overlap_box, overlap_slot, contact_overlap, aligned)
            )

        for metric in slot_metrics:
            slot_index, score, overlap_box, overlap_slot, contact_overlap, aligned = metric
            other_contact_overlap = max(
                (
                    overlap
                    for other_index, overlap in all_contact_overlaps
                    if other_index != slot_index
                ),
                default=0.0,
            )
            # Only flag a bay spill when two neighboring bays claim a similar
            # share of the tire-contact band. A decisive overlap with one bay
            # should resolve to that bay instead of being treated as a fault.
            overlap_violation = (
                other_contact_overlap > overlap_tolerance
                and other_contact_overlap >= contact_overlap - 0.15
            )
            candidates.append(
                (
                    score,
                    detection_index,
                    slot_index,
                    overlap_box,
                    overlap_slot,
                    aligned,
                    overlap_violation,
                )
            )

    matches: dict[int, tuple[int, float, float, bool, bool]] = {}
    used_slots: set[int] = set()
    for (
        score,
        detection_index,
        slot_index,
        overlap_box,
        overlap_slot,
        aligned,
        overlap_violation,
    ) in sorted(candidates, reverse=True):
        if detection_index in matches or slot_index in used_slots:
            continue
        matches[detection_index] = (
            slot_index, overlap_box, overlap_slot, aligned, overlap_violation
        )
        used_slots.add(slot_index)
    return matches


class ParkingValidationTracker:
    """Smooth track movement and parking decisions across consecutive frames."""

    def __init__(
        self,
        fps: float = 30.0,
        stationary_seconds: float = PARKING_STATIONARY_SECONDS,
        initial_check_grace: bool = False,
        require_assignment: bool = False,
        layout_inferred: bool = False,
        movement_threshold_px_s: float = MOVEMENT_THRESHOLD_PX_PER_SECOND,
    ) -> None:
        self.fps = max(float(fps), 1.0)
        self.stationary_frames = max(1, int(self.fps * stationary_seconds))
        self.lost_grace_frames = max(1, int(self.fps * TRACK_LOST_GRACE_SECONDS))
        self.initial_check_grace = initial_check_grace
        self.require_assignment = require_assignment
        self.layout_inferred = layout_inferred
        self.movement_threshold_px_s = max(0.0, float(movement_threshold_px_s))
        self.frame_number = 0
        self.tracks: dict[int, dict[str, Any]] = {}
        self.slot_states: dict[str, dict[str, Any]] = {}

    def reset_for_scene(self) -> None:
        """Drop temporal vehicle and occupancy history after a camera cut."""
        self.frame_number = 0
        self.tracks.clear()
        self.slot_states.clear()

    def update(
        self,
        detections: list[dict[str, Any]],
        polygons: list[dict[str, Any]],
        frame_shape: tuple[int, ...],
        db: ParkingDatabase = database,
    ) -> list[dict[str, Any]]:
        self.frame_number += 1
        matches = _match_detections_to_slots(detections, polygons)
        # Historical uploads and unassigned facility videos do not consult
        # booking identity/status. Avoid an SQLite read on every video frame;
        # only the live assigned-bay flow needs this lookup.
        bookings = db.list_bookings() if self.require_assignment else []
        current_time = now_local()
        active_by_slot: dict[str, dict[str, Any]] = {}
        for row in bookings:
            if row["status"] in {"Reserved", "Occupied"} and (
                parse_datetime(row["start_time"]) <= current_time < parse_datetime(row["end_time"])
            ):
                active_by_slot[row["slot_id"]] = row
            elif row["status"] == "Expired":
                active_by_slot.setdefault(row["slot_id"], row)
        result = []
        present_ids: set[int] = set()

        for index, detection in enumerate(detections):
            item = dict(detection)
            track_id = item.get("track_id")
            state = None
            if track_id is not None:
                track_id = int(track_id)
                present_ids.add(track_id)
                center = self._center(item["box"])
                state = self.tracks.get(track_id)
                # If vehicle was already present at the start of video and inside a slot, it starts stationary
                initially_parked = (
                    self.initial_check_grace
                    and self.frame_number == 1
                    and index in matches
                    and (matches[index][3] or matches[index][1] >= 0.20)
                )
                if state is None:
                    state = {
                        "first_seen": self.frame_number - (self.stationary_frames if initially_parked else 0),
                        "last_seen": self.frame_number,
                        "anchor": center,
                        "stationary": initially_parked,
                        "slot_id": None,
                        "last_match_frame": 0,
                        "last_overlap_box": 0.0,
                        "last_center_inside": False,
                        "last_overlap_violation": False,
                        "last_center": center,
                        "last_observed_frame": self.frame_number,
                        "observations": 1,
                        "speed_px_s": 0.0,
                        "speed_ema_px_s": 0.0,
                        "last_motion_frame": self.frame_number,
                        "moving_votes": 0,
                    }
                    self.tracks[track_id] = state
                else:
                    elapsed_frames = max(1, self.frame_number - state["last_observed_frame"])
                    displacement = float(np.linalg.norm(np.subtract(center, state["last_center"])))
                    instant_speed = displacement * self.fps / elapsed_frames
                    state["speed_px_s"] = instant_speed
                    state["speed_ema_px_s"] = (
                        0.65 * state["speed_ema_px_s"] + 0.35 * instant_speed
                    )
                    state["observations"] += 1
                    if state["speed_ema_px_s"] >= self.movement_threshold_px_s:
                        state["moving_votes"] = min(3, state["moving_votes"] + 1)
                        state["last_motion_frame"] = self.frame_number
                    else:
                        state["moving_votes"] = max(0, state["moving_votes"] - 1)
                    if state["moving_votes"] >= 2:
                        state["stationary"] = False
                        state["first_seen"] = self.frame_number
                        state["anchor"] = center
                    elif (
                        state["observations"] >= 2
                        and self.frame_number - state["last_motion_frame"] >= self.stationary_frames
                    ):
                        state["stationary"] = True
                    state["last_center"] = center
                    state["last_observed_frame"] = self.frame_number
                    state["last_seen"] = self.frame_number

            match = matches.get(index)
            if match is not None and state is not None:
                state["last_match_frame"] = self.frame_number
                state["last_overlap_box"] = match[1]
                state["last_center_inside"] = match[3]
                state["last_overlap_violation"] = match[4]
            elif (
                state is not None
                and state.get("slot_id")
                and self.frame_number - state["last_match_frame"] <= self.lost_grace_frames
            ):
                previous_slot_index = next(
                    (
                        slot_index
                        for slot_index, candidate in enumerate(polygons)
                        if candidate["slot_id"] == state["slot_id"]
                    ),
                    None,
                )
                if previous_slot_index is not None:
                    match = (
                        previous_slot_index,
                        state["last_overlap_box"],
                        0.0,
                        state["last_center_inside"],
                        state["last_overlap_violation"],
                    )
            slot = polygons[match[0]] if match else None
            slot_id = slot["slot_id"] if slot else None
            if state is not None:
                # Keep a prior match only while the short lost-detection grace
                # above is active; otherwise release the stall immediately.
                state["slot_id"] = slot_id
            stationary = bool(state and state["stationary"])
            overlap_box = match[1] if match else 0.0
            # Match metadata represents the tolerant ground-contact test or
            # sufficient lower-box overlap; full body-box overlap is not used
            # to overrule a valid ground-plane match.
            position_inside_tolerance = match[3] if match else False
            overlap_violation = bool(match and match[4])
            reason_code = None

            if not stationary:
                validation = "Moving / Entering"
            elif not polygons:
                validation = "Parking Unverified"
            elif self.layout_inferred:
                # Auto-detected geometry can support bay matching but cannot
                # prove legal parking until it is aligned to a trusted camera map.
                validation = "Parking Unverified"
            elif slot is None:
                # Uploaded videos and auto-calibrated webcams only have
                # inferred geometry. A missed or incomplete bay map cannot
                # prove that a stationary vehicle is illegally parked.
                validation = "Parking Unverified" if self.layout_inferred else "Wrongly Parked"
                if validation == "Wrongly Parked":
                    reason_code = "OUTSIDE_SLOT"
            else:
                compatible_type = slot.get("compatible_vehicle_type", "Any")
                aligned = position_inside_tolerance
                subtype_known = item.get("vehicle_type") not in {"Vehicle", "Other vehicle"}
                if (
                    self.require_assignment
                    and subtype_known
                    and compatible_type not in {"Any", item["vehicle_type"]}
                ):
                    validation = "Wrongly Parked"
                    reason_code = "WRONG_VEHICLE_CLASS"
                elif not aligned:
                    validation = "Wrongly Parked"
                    reason_code = "OUTSIDE_SLOT"
                elif overlap_violation:
                    validation = "Wrongly Parked"
                    reason_code = "LINE_CROSSING"
                elif self.require_assignment:
                    booking = active_by_slot.get(slot_id)
                    if booking is None:
                        validation = "Unassigned Vehicle"
                        reason_code = "UNASSIGNED_SLOT"
                    elif booking["status"] == "Expired":
                        validation = "Expired Parking"
                        reason_code = "EXPIRED_BOOKING"
                    elif subtype_known and booking["vehicle_type"] != item["vehicle_type"]:
                        validation = "Wrongly Parked"
                        reason_code = "WRONG_VEHICLE_CLASS"
                    else:
                        validation = "Correctly Parked"
                else:
                    validation = "Correctly Parked"

            item.update(
                slot_id=slot_id,
                validation=validation,
                parking_status=validation,
                reason_code=reason_code,
                stationary=stationary,
                moving=(
                    True if state and state["moving_votes"] >= 2
                    else False if stationary
                    else None
                ),
                speed_px_s=round(float(state["speed_ema_px_s"]), 2) if state else None,
                booking_assignment_verified=bool(
                    self.require_assignment and validation == "Correctly Parked"
                ),
                plate_identity_verified=False,
                vehicle_subtype_verified=(
                    item.get("vehicle_type") not in {"Vehicle", "Other vehicle"}
                ),
            )
            if state is not None:
                state["validation"] = validation
            result.append(item)

        for track_id, state in self.tracks.items():
            if track_id not in present_ids and (
                self.frame_number - state["last_seen"] > self.lost_grace_frames
            ):
                state["slot_id"] = None

        self.slot_states = {slot["slot_id"]: {"status": "VACANT"} for slot in polygons}
        for track_id, state in self.tracks.items():
            if track_id in present_ids or not state.get("slot_id"):
                continue
            if self.frame_number - state["last_seen"] > self.lost_grace_frames:
                continue
            status = self._slot_status(state.get("validation"))
            if status != "VACANT":
                self.slot_states[state["slot_id"]] = {
                    "status": status,
                    "track_id": track_id,
                }
        for item in result:
            slot_id = item["slot_id"]
            if slot_id is None:
                continue
            mapped = self._slot_status(item["validation"])
            current = self.slot_states[slot_id]["status"]
            if current == "VACANT" or mapped in {
                "CORRECTLY PARKED",
                "WRONGLY PARKED",
            }:
                self.slot_states[slot_id] = {
                    "status": mapped,
                    "track_id": item.get("track_id"),
                }
        return result

    @staticmethod
    def _center(box: list[float]) -> tuple[float, float]:
        x1, y1, x2, y2 = map(float, box)
        return (x1 + x2) / 2, (y1 + y2) / 2

    @staticmethod
    def _slot_status(validation: str | None) -> str:
        if validation == "Correctly Parked":
            return "CORRECTLY PARKED"
        if validation in {"Wrongly Parked", "Expired Parking", "Unassigned Vehicle"}:
            return "WRONGLY PARKED"
        if validation in {
            "Moving / Entering",
            "Parking Unverified",
            "Layout Not Detected",
        }:
            return "MOVING / PENDING"
        return "VACANT"

    def summary(self) -> dict[str, Any]:
        counts = {
            "total_slots": len(self.slot_states),
            "occupied_slots": sum(
                state["status"] != "VACANT" for state in self.slot_states.values()
            ),
            "vacant_slots": sum(
                state["status"] == "VACANT" for state in self.slot_states.values()
            ),
            "moving_slots": sum(
                state["status"] == "MOVING / PENDING"
                for state in self.slot_states.values()
            ),
            "wrongly_parked_slots": sum(
                state["status"] == "WRONGLY PARKED"
                for state in self.slot_states.values()
            ),
            "slots": self.slot_states.copy(),
        }
        return counts


def validate_detections(
    detections: list[dict[str, Any]],
    frame_shape: tuple[int, ...],
    db: ParkingDatabase = database,
    polygons: list[dict[str, Any]] | None = None,
    tracker: ParkingValidationTracker | None = None,
) -> list[dict[str, Any]]:
    height, width = frame_shape[:2]
    if polygons is None:
        polygons = load_slot_polygons(width, height)
    if tracker is not None:
        return tracker.update(detections, polygons, frame_shape, db)

    matches = _match_detections_to_slots(detections, polygons)
    bookings = db.list_bookings()
    active_by_slot = {
        row["slot_id"]: row for row in bookings
        if row["status"] in {"Reserved", "Occupied", "Expired"}
    }
    output = []
    for index, detection in enumerate(detections):
        match = matches.get(index)
        slot = polygons[match[0]] if match else None
        booking = active_by_slot.get(slot["slot_id"]) if slot else None
        if not polygons:
            validation = "Parking Unverified"
        elif slot is None:
            validation = "Wrongly Parked"
        elif (
            slot.get("compatible_vehicle_type", "Any") not in {"Any", detection["vehicle_type"]}
            or not match[3]
            or match[4]
        ):
            validation = "Wrongly Parked"
        elif booking and booking["status"] == "Expired":
            db.update_alert_vehicle_detected(booking["booking_id"])
            validation = "Expired Parking"
        elif booking and booking["vehicle_type"] == detection["vehicle_type"]:
            validation = "Correctly Parked"
        else:
            validation = "Unassigned Vehicle"
        output.append(
            {
                **detection,
                "slot_id": slot["slot_id"] if slot else None,
                "validation": validation,
                "parking_status": validation,
            }
        )
    return output


def parking_slot_occupancy(
    detections: list[dict[str, Any]],
    frame_shape: tuple[int, ...],
    polygons: list[dict[str, Any]] | None = None,
) -> list[dict[str, str]]:
    height, width = frame_shape[:2]
    if polygons is None:
        polygons = load_slot_polygons(width, height)
    matches = _match_detections_to_slots(detections, polygons)
    occupied_slots = {
        polygons[match[0]]["slot_id"] for match in matches.values()
    }
    return [
        {
            "slot_id": slot["slot_id"],
            "status": "OCCUPIED" if slot["slot_id"] in occupied_slots else "VACANT",
        }
        for slot in polygons
    ]
