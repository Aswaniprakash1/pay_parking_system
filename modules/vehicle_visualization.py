"""Consistent vehicle and parking-slot overlays for video and webcam frames."""

from typing import Any

import cv2
import numpy as np

from modules.parking_validation import (
    ParkingValidationTracker,
    load_slot_polygons,
    parking_slot_occupancy,
    validate_detections,
)
from modules.vehicle_ids import display_vehicle_id


_VEHICLE_COLORS = {
    "Correctly Parked": (45, 170, 55),
    "Wrongly Parked": (40, 45, 225),
    "Expired Parking": (0, 130, 255),
    "Unassigned Vehicle": (40, 45, 225),
    "Layout Not Detected": (130, 130, 130),
    "Parking Unverified": (130, 130, 130),
    "Moving / Entering": (0, 210, 255),
}
_MOVING_COLOR = (235, 90, 30)       # Blue in BGR
_STATIONARY_COLOR = (0, 220, 255)   # Yellow in BGR
_STATUS_LABELS = {
    "Correctly Parked": "CORRECTLY PARKED",
    "Wrongly Parked": "WRONGLY PARKED",
    "Expired Parking": "EXPIRED PARKING",
    "Unassigned Vehicle": "WRONG SLOT · UNASSIGNED",
    "Layout Not Detected": "LAYOUT NOT DETECTED",
    "Parking Unverified": "PARKING UNVERIFIED",
    "Moving / Entering": "MOVING / PENDING",
}
_SLOT_COLORS = {
    "OCCUPIED": (40, 45, 225),
    "VACANT": (45, 190, 55),
    "PENDING": (0, 190, 255),
}


def annotate_frame(
    frame: np.ndarray,
    detections: list[dict[str, Any]],
    polygons: list[dict[str, Any]] | None = None,
    tracker: ParkingValidationTracker | None = None,
    slot_occupancy: dict[str, str] | None = None,
    compact: bool = False,
    validated_detections: list[dict[str, Any]] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    if polygons is None:
        polygons = load_slot_polygons(width, height)
    validated = validated_detections
    if validated is None:
        validated = validate_detections(
            detections, annotated.shape, polygons=polygons, tracker=tracker
        )
    if tracker is None:
        occupancy = {
            slot["slot_id"]: slot["status"]
            for slot in parking_slot_occupancy(detections, annotated.shape, polygons)
        }
    else:
        # Use the tracker's exclusive, temporally-smoothed assignments for
        # both slot colors and the capacity HUD. Independent stateless matching
        # can disagree with the same frame's green/red vehicle decisions.
        occupancy = {
            slot["slot_id"]: (
                "OCCUPIED"
                if tracker.slot_states.get(slot["slot_id"], {}).get("status", "VACANT")
                in {"CORRECTLY PARKED", "WRONGLY PARKED"}
                else "PENDING"
            )
            for slot in polygons
        }
    if slot_occupancy is not None:
        # The crop classifier supplies the main empty/occupied signal. A
        # stationary YOLO/ByteTrack assignment can promote an empty prediction,
        # while moving/entering tracks cannot turn a bay red on a single pass.
        for slot in polygons:
            slot_id = slot["slot_id"]
            model_status = slot_occupancy.get(slot_id, "VACANT")
            if model_status == "OCCUPIED" or occupancy.get(slot_id) == "OCCUPIED":
                occupancy[slot_id] = "OCCUPIED"
            elif model_status == "VACANT":
                occupancy[slot_id] = "VACANT"
            else:
                occupancy[slot_id] = "PENDING"
    # A frame HUD cannot fit on dense parking-lot views without hiding bays.
    # Those views show counts in the Streamlit summary and per-slot table.
    if polygons and len(polygons) <= 32 and all(
        status != "PENDING" for status in occupancy.values()
    ):
        _draw_capacity_panel(annotated, occupancy, validated, polygons)
    slot_states = tracker.slot_states if tracker is not None else {}
    if tracker is None:
        for detection in validated:
            if detection.get("slot_id") is None:
                continue
            status = detection["validation"]
            if status == "Correctly Parked":
                slot_states[detection["slot_id"]] = {"status": "CORRECTLY PARKED"}
            elif status in {"Wrongly Parked", "Expired Parking", "Unassigned Vehicle"}:
                slot_states[detection["slot_id"]] = {"status": "WRONGLY PARKED"}
            elif occupancy[detection["slot_id"]] == "OCCUPIED":
                slot_states[detection["slot_id"]] = {"status": "MOVING / PENDING"}

    reserved_labels: list[tuple[int, int, int, int]] = []
    slot_contours_by_color: dict[tuple[int, int, int], list[np.ndarray]] = {}
    for slot in polygons:
        status = occupancy.get(slot["slot_id"], "PENDING")
        color = _SLOT_COLORS[status]
        slot_contours_by_color.setdefault(color, []).append(
            np.asarray(slot["points"], dtype=np.int32)
        )
        label_rect = _draw_slot_label(
            annotated,
            str(slot["slot_id"]),
            slot["points"],
            color,
        )
        if label_rect[2] > label_rect[0] and label_rect[3] > label_rect[1]:
            reserved_labels.append(label_rect)
    # Grouping same-color polygons cuts hundreds of Python-to-OpenCV calls per
    # frame on dense lots without changing slot geometry or status colors.
    for color, contours in slot_contours_by_color.items():
        cv2.polylines(
            annotated, contours, True, color, 1, lineType=cv2.LINE_AA
        )

    compact_candidates = [
        item for item in validated
        if not (item.get("validation") == "Correctly Parked" and item.get("stationary") is True)
    ]
    compact_label_ids = {
        id(item) for item in sorted(
            compact_candidates,
            key=lambda item: (
                item.get("validation") != "Wrongly Parked",
                item.get("moving") is not True,
                -float(item.get("confidence", 0.0)),
            ),
        )[:24]
    }
    for detection in sorted(
        validated, key=lambda item: (item["box"][1], item["box"][0])
    ):
        x1, y1, x2, y2 = map(int, detection["box"])
        validation = detection["validation"]
        if detection.get("moving") is True and validation == "Moving / Entering":
            color = _MOVING_COLOR
        elif detection.get("stationary") is True and validation in {
            "Parking Unverified", "Layout Not Detected"
        }:
            color = _STATIONARY_COLOR
        else:
            color = _VEHICLE_COLORS[validation]
        show_label = not compact or id(detection) in compact_label_ids
        cv2.rectangle(
            annotated, (x1, y1), (x2, y2), color,
            1 if compact else 2, lineType=cv2.LINE_AA
        )
        if not show_label or (compact and validation == "Correctly Parked"):
            continue
        track_id = detection["track_id"]
        identity = display_vehicle_id(track_id) if track_id is not None else "V pending"
        _draw_vehicle_label(
            annotated,
            (
                f"{identity} · {detection['vehicle_type']}",
                (
                    ("MOVING" if detection.get("moving") is True else
                     "STATIONARY" if detection.get("stationary") is True else "ASSESSING")
                    + (f" · {detection['speed_px_s']:.1f}px/s" if detection.get("speed_px_s") is not None else "")
                    + f" · {_STATUS_LABELS[validation]}"
                    + (f" · {detection.get('slot_id')}" if detection.get("slot_id") else "")
                    + (f" · {detection['reason_code']}" if detection.get("reason_code") else "")
                ),
            ),
            (x1, y1, x2, y2),
            color,
            reserved_labels,
        )

    return annotated, validated


def _draw_capacity_panel(
    image: np.ndarray,
    occupancy: dict[str, str],
    detections: list[dict[str, Any]],
    slot_polygons: list[dict[str, Any]] | None = None,
) -> None:
    """Draw a compact HUD only where it will not cover parking-slot geometry."""
    height, width = image.shape[:2]
    total = len(occupancy)
    occupied = sum(status == "OCCUPIED" for status in occupancy.values())
    available = max(total - occupied, 0)
    occupancy_rate = occupied / total if total else 0.0
    correctly_parked = sum(
        item.get("validation") == "Correctly Parked" for item in detections
    )
    wrongly_parked = sum(
        item.get("validation") in {"Wrongly Parked", "Expired Parking", "Unassigned Vehicle"}
        for item in detections
    )

    scale = float(np.clip(width / 2400.0, 0.48, 0.78))
    margin = max(8, int(width * 0.008))
    panel_width = min(width - margin * 2, max(220, int(width * 0.15)))
    panel_height = max(154, int(192 * scale / 0.60))
    if panel_width + margin * 2 > width or panel_height + margin * 2 > height:
        return
    candidates = []
    xs = (margin, width - panel_width - margin, (width - panel_width) // 2)
    ys = (margin, height - panel_height - margin, (height - panel_height) // 2)
    for y in ys:
        for x in xs:
            candidate = (int(x), int(y))
            if candidate not in candidates:
                candidates.append(candidate)
    x1, y1 = margin, margin
    if slot_polygons:
        covered = np.zeros((height, width), dtype=np.uint8)
        for slot in slot_polygons:
            points = np.asarray(slot["points"], dtype=np.int32)
            cv2.fillPoly(covered, [points], 255)
        best = min(
            candidates,
            key=lambda point: int(np.count_nonzero(
                covered[point[1]:point[1] + panel_height,
                        point[0]:point[0] + panel_width]
            )),
        )
        panel_area = panel_width * panel_height
        covered_area = np.count_nonzero(
            covered[best[1]:best[1] + panel_height,
                    best[0]:best[0] + panel_width]
        )
        if covered_area / max(panel_area, 1) > 0.04:
            return
        x1, y1 = best
    x2, y2 = x1 + panel_width, y1 + panel_height
    if x2 <= x1 or y2 <= y1:
        return

    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (17, 27, 43), cv2.FILLED)
    cv2.addWeighted(overlay, 0.91, image, 0.09, 0, image)
    cv2.rectangle(image, (x1, y1), (x2, y2), (65, 85, 112), 1, cv2.LINE_AA)

    pad = max(10, int(panel_width * 0.055))
    font = cv2.FONT_HERSHEY_SIMPLEX
    title_scale = max(0.42, scale * 0.78)
    body_scale = max(0.34, scale * 0.67)
    small_scale = max(0.29, scale * 0.55)
    line = max(18, int(25 * scale / 0.60))
    y = y1 + pad + int(16 * scale / 0.60)
    cv2.putText(image, "PARKING CAPACITY", (x1 + pad, y), font, title_scale,
                (242, 246, 252), 1, cv2.LINE_AA)
    y += line
    cv2.putText(image, "TOTAL SPACES", (x1 + pad, y), font, small_scale,
                (194, 205, 219), 1, cv2.LINE_AA)
    total_text = str(total)
    total_size = cv2.getTextSize(total_text, font, body_scale, 1)[0][0]
    cv2.putText(image, total_text, (x2 - pad - total_size, y + 2), font,
                body_scale, (242, 246, 252), 1, cv2.LINE_AA)

    card_top = y + max(10, int(10 * scale / 0.60))
    card_bottom = min(y2 - pad, card_top + max(34, int(44 * scale / 0.60)))
    mid = (x1 + x2) // 2
    cv2.rectangle(image, (x1 + pad, card_top), (mid - 3, card_bottom),
                  (24, 48, 48), cv2.FILLED)
    cv2.rectangle(image, (mid + 3, card_top), (x2 - pad, card_bottom),
                  (55, 35, 43), cv2.FILLED)
    cv2.putText(image, "AVAILABLE", (x1 + pad + 5, card_top + int(13 * scale / 0.60)),
                font, small_scale, (96, 220, 143), 1, cv2.LINE_AA)
    cv2.putText(image, str(available), (x1 + pad + 5, card_bottom - 5),
                font, body_scale, (96, 220, 143), 1, cv2.LINE_AA)
    cv2.putText(image, "OCCUPIED", (mid + 8, card_top + int(13 * scale / 0.60)),
                font, small_scale, (115, 120, 255), 1, cv2.LINE_AA)
    cv2.putText(image, str(occupied), (mid + 8, card_bottom - 5),
                font, body_scale, (115, 120, 255), 1, cv2.LINE_AA)

    occupancy_y = card_bottom + max(20, int(27 * scale / 0.60))
    cv2.putText(image, f"OCCUPANCY  {occupancy_rate * 100:.1f}%",
                (x1 + pad, occupancy_y), font, small_scale,
                (219, 228, 239), 1, cv2.LINE_AA)
    bar_y = min(y2 - pad - 5, occupancy_y + max(8, int(11 * scale / 0.60)))
    bar_left, bar_right = x1 + pad, x2 - pad
    if bar_right > bar_left:
        cv2.rectangle(image, (bar_left, bar_y), (bar_right, bar_y + 6),
                      (63, 81, 101), cv2.FILLED)
        fill_right = bar_left + int((bar_right - bar_left) * occupancy_rate)
        if fill_right > bar_left:
            cv2.rectangle(image, (bar_left, bar_y), (fill_right, bar_y + 6),
                          (76, 157, 225), cv2.FILLED)

    status_y = min(y2 - 6, bar_y + max(18, int(22 * scale / 0.60)))
    cv2.putText(image, f"CORRECT {correctly_parked}   WRONG {wrongly_parked}",
                (x1 + pad, status_y), font, small_scale,
                (219, 228, 239), 1, cv2.LINE_AA)


def _draw_slot_label(
    image: np.ndarray,
    text: str,
    points: np.ndarray,
    color: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    image_height, image_width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    points = np.asarray(points, dtype=np.int32)
    if points.ndim != 2 or len(points) < 3:
        return 0, 0, 0, 0
    _, _, slot_width, slot_height = cv2.boundingRect(points)
    lines = (text,)
    moments = cv2.moments(points)
    if abs(moments["m00"]) > 1e-6:
        center_x = moments["m10"] / moments["m00"]
        center_y = moments["m01"] / moments["m00"]
    else:
        center_x = float(np.mean(points[:, 0]))
        center_y = float(np.mean(points[:, 1]))

    chosen = None
    contour = points.reshape((-1, 1, 2))
    # Fit the complete bold ID inside the actual polygon. Because polygon
    # coordinates scale with the frame, label size scales with resolution.
    for scale in np.arange(0.46, 0.19, -0.02):
        scale = float(scale)
        thickness = 1
        metrics = [cv2.getTextSize(line, font, scale, thickness) for line in lines]
        text_width = max(size[0][0] for size in metrics)
        text_height = sum(size[0][1] + size[1] for size in metrics) + (2 if len(lines) > 1 else 0)
        padding_x, padding_y = 2, 1
        label_width = text_width + padding_x * 2
        label_height = text_height + padding_y * 2
        if label_width > slot_width - 2 or label_height > slot_height - 2:
            continue
        x = int(round(center_x - label_width / 2))
        y = int(round(center_y - label_height / 2))
        corners = ((x + 1, y + 1), (x + label_width - 1, y + 1),
                   (x + 1, y + label_height - 1),
                   (x + label_width - 1, y + label_height - 1))
        if not all(
            cv2.pointPolygonTest(contour, (float(px), float(py)), False) >= 0
            for px, py in corners
        ):
            continue
        if x < 0 or y < 0 or x + label_width >= image_width or y + label_height >= image_height:
            continue
        chosen = (scale, thickness, metrics, x, y, label_width, label_height, padding_x, padding_y)
        break

    if chosen is None:
        # Very small or cropped polygons cannot hold a legible full ID without
        # crossing a neighboring boundary. Leave their geometry untouched.
        return 0, 0, 0, 0

    scale, thickness, metrics, x, y, label_width, label_height, padding_x, padding_y = chosen
    cv2.rectangle(
        image, (x, y), (x + label_width, y + label_height), color, cv2.FILLED
    )
    baseline_y = y + padding_y
    for line, ((_, text_height), baseline) in zip(lines, metrics):
        baseline_y += text_height
        cv2.putText(image, line, (x + padding_x, baseline_y), font, scale,
                    (10, 14, 20), thickness + 2, lineType=cv2.LINE_AA)
        cv2.putText(image, line, (x + padding_x, baseline_y), font, scale,
                    (255, 255, 255), thickness, lineType=cv2.LINE_AA)
        baseline_y += baseline + (2 if len(lines) > 1 else 0)
    return x, y, x + label_width, y + label_height


def _draw_vehicle_label(
    image: np.ndarray,
    lines: tuple[str, str],
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    reserved: list[tuple[int, int, int, int]],
) -> tuple[int, int, int, int]:
    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.44
    max_text_width = max(width - 12, 12)
    while scale > 0.28:
        measured = [
            cv2.getTextSize(text, font, scale, 1)[0][0] for text in lines
        ]
        if max(measured) <= max_text_width:
            break
        scale -= 0.04

    text_sizes = [
        cv2.getTextSize(text, font, scale, 1) for text in lines
    ]
    text_width = min(max(size[0][0] for size in text_sizes), max_text_width)
    line_height = max(size[0][1] + size[1] for size in text_sizes)
    padding = 4
    label_width = text_width + padding * 2
    label_height = line_height * 2 + padding * 2
    x1, y1, x2, y2 = box
    x_positions = (x1, x2 - label_width)
    y_positions = []
    for offset in range(0, height + label_height, label_height + 2):
        y_positions.extend((y1 - label_height - offset, y2 + 1 + offset))

    candidates = []
    for y in y_positions:
        for x in x_positions:
            clamped_x = int(np.clip(x, 2, max(width - label_width - 2, 2)))
            clamped_y = int(np.clip(y, 2, max(height - label_height - 2, 2)))
            rect = (
                clamped_x,
                clamped_y,
                clamped_x + label_width,
                clamped_y + label_height,
            )
            if rect not in candidates:
                candidates.append(rect)

    label_rect = next(
        (
            rect
            for rect in candidates
            if not any(_rectangles_overlap(rect, existing) for existing in reserved)
        ),
        candidates[0],
    )
    left, top, right, bottom = label_rect
    cv2.rectangle(image, (left, top), (right, bottom), color, cv2.FILLED)
    for index, text in enumerate(lines):
        baseline_y = top + padding + (index + 1) * line_height - 2
        cv2.putText(
            image,
            text,
            (left + padding, baseline_y),
            font,
            scale,
            (255, 255, 255),
            1,
            lineType=cv2.LINE_AA,
        )
    reserved.append(label_rect)
    return label_rect


def _rectangles_overlap(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> bool:
    return (
        first[0] < second[2]
        and first[2] > second[0]
        and first[1] < second[3]
        and first[3] > second[1]
    )
