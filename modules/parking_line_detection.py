"""Automatic painted-line detection and parking-bay polygon calibration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from config import (
    PARKING_LINE_BRIGHTNESS_THRESHOLD,
    PARKING_LINE_MAX_SKEW,
    PARKING_LINE_MIN_SUPPORT_RATIO,
    PARKING_LINE_SATURATION_MAX,
    PARKING_SLOT_MIN_WIDTH_RATIO,
)


class ParkingLineDetector:
    """Detect painted dividers in either bay orientation and form slot polygons."""

    def __init__(self, slot_id_prefix: str = "SLOT-") -> None:
        self.slot_id_prefix = slot_id_prefix

    @staticmethod
    def _paint_mask(frame: np.ndarray) -> np.ndarray:
        height, width = frame.shape[:2]
        # Scale morphology with the source resolution.  Fixed 25 px kernels
        # erase thin paint in small uploads and miss local contrast in 4K clips.
        kernel_size = max(9, int(round(min(height, width) * .025)) | 1)
        if frame.ndim == 2:
            gray = frame
            saturation = np.zeros_like(gray)
            value = gray
        else:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            saturation, value = hsv[:, :, 1], hsv[:, :, 2]
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        top_hat = cv2.morphologyEx(
            gray, cv2.MORPH_TOPHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size)),
        )
        white_paint = (
            (value >= PARKING_LINE_BRIGHTNESS_THRESHOLD)
            & (saturation <= PARKING_LINE_SATURATION_MAX)
        )
        local_white = (
            (top_hat >= 8)
            & (value >= 125)
            & (saturation <= PARKING_LINE_SATURATION_MAX)
        )
        # Yellow bay paint is common and has high HSV saturation, so it must
        # be admitted separately from white paint.  Restrict the hue band to
        # yellow and require local contrast to avoid admitting colored cars.
        if frame.ndim == 2:
            yellow = np.zeros_like(gray, dtype=bool)
        else:
            hue = hsv[:, :, 0]
            yellow = (
                (hue >= 15) & (hue <= 38) & (saturation >= 55)
                & (value >= 120) & (top_hat >= 8)
            )
        paint = np.where(
            local_white | (white_paint & (top_hat >= 6)) | yellow,
            255, 0,
        ).astype(np.uint8)
        edges = cv2.Canny(gray, 45, 135)
        mask = cv2.bitwise_or(
            paint,
            cv2.bitwise_and(
                edges,
                cv2.dilate(paint, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))),
            ),
        )
        return cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(
                cv2.MORPH_RECT, (3, max(3, int(round(height * .012)) | 1))
            ),
        )

    @staticmethod
    def _find_dividers(masks: list[np.ndarray]) -> list[dict[str, float]]:
        height, width = masks[0].shape
        segments = []
        min_length = max(28, int(height * .055))
        for mask in masks:
            lines = cv2.HoughLinesP(
                mask, 1, np.pi / 360, max(16, int(min_length * .38)),
                minLineLength=min_length, maxLineGap=max(14, int(height * .035)),
            )
            if lines is None:
                continue
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                dx, dy = float(x2 - x1), float(y2 - y1)
                if abs(dy) < height * .07:
                    continue
                slope = dx / dy
                # The model x(y) supports slanted dividers from oblique views.
                # Near-horizontal road markings are rejected by the dy floor.
                if abs(slope) > .8:
                    continue
                segments.append({
                    "slope": slope,
                    "intercept": float(x1) - slope * float(y1),
                    "y_min": float(min(y1, y2)),
                    "y_max": float(max(y1, y2)),
                    "support": float(np.hypot(dx, dy)),
                })
        if not segments:
            return []

        ref_y = height * .5
        groups: list[list[dict[str, float]]] = []
        for line in sorted(segments, key=lambda item: item["support"], reverse=True):
            x = line["intercept"] + line["slope"] * ref_y
            group = next((g for g in groups
                          if abs(g[0]["slope"] - line["slope"]) <= .25
                          and abs((g[0]["intercept"] + g[0]["slope"] * ref_y) - x)
                          <= max(8, width * .025)), None)
            if group is None:
                groups.append([line])
            else:
                group.append(line)

        fitted = []
        for group in groups:
            points = []
            for line in group:
                for y in (line["y_min"], line["y_max"]):
                    points.append((line["intercept"] + line["slope"] * y, y))
            values = np.asarray(points, dtype=np.float32)
            if np.ptp(values[:, 1]) < height * .10:
                continue
            slope, intercept = np.polyfit(values[:, 1], values[:, 0], 1)
            fitted.append({
                "slope": float(slope), "intercept": float(intercept),
                "y_min": float(values[:, 1].min()),
                "y_max": float(values[:, 1].max()),
                "support": float(sum(line["support"] for line in group)),
            })
        if not fitted:
            return []
        strongest = max(line["support"] for line in fitted)
        fitted = [line for line in fitted
                  if line["support"] >= strongest * PARKING_LINE_MIN_SUPPORT_RATIO
                  and abs(line["slope"]) <= PARKING_LINE_MAX_SKEW
                  and line["y_max"] - line["y_min"] >= height * .20]
        fitted.sort(key=lambda line: line["intercept"] + line["slope"] * ref_y)

        min_gap = max(12., width * PARKING_SLOT_MIN_WIDTH_RATIO)
        dividers = []
        for line in fitted:
            x = line["intercept"] + line["slope"] * ref_y
            duplicate = next((i for i, kept in enumerate(dividers)
                              if abs(x - (kept["intercept"] + kept["slope"] * ref_y)) < min_gap), None)
            if duplicate is None:
                dividers.append(line)
            elif line["support"] > dividers[duplicate]["support"]:
                dividers[duplicate] = line

        while len(dividers) >= 4:
            dividers.sort(key=lambda line: line["intercept"] + line["slope"] * ref_y)
            gaps = np.diff([line["intercept"] + line["slope"] * ref_y for line in dividers])
            typical = float(np.median(gaps))
            close = next((i for i, gap in enumerate(gaps) if gap < typical * .60), None)
            if close is None:
                break
            remove = close if dividers[close]["support"] < dividers[close + 1]["support"] else close + 1
            dividers.pop(remove)
        return sorted(dividers, key=lambda line: line["intercept"] + line["slope"] * ref_y)

    @staticmethod
    def _horizontal_markers(
        masks: list[np.ndarray], x_min: float, x_max: float
    ) -> list[float]:
        height, width = masks[0].shape
        x1, x2 = max(0, int(x_min)), min(width, int(x_max))
        if x2 - x1 < width * .12:
            return []
        kernel_w = max(15, int(width * .025))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 1))
        support = np.zeros(height, dtype=np.float32)
        for mask in masks:
            horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            support += np.count_nonzero(horizontal[:, x1:x2], axis=1)
        support /= len(masks)
        rows = np.flatnonzero(support >= max(kernel_w, (x2 - x1) * .025))
        groups: list[list[int]] = []
        for row in rows:
            if not groups or row - groups[-1][-1] > 4:
                groups.append([int(row)])
            else:
                groups[-1].append(int(row))
        return [float(np.average(g, weights=np.maximum(support[g], 1.))) for g in groups]

    @staticmethod
    def _horizontal_rungs(masks: list[np.ndarray]) -> list[dict[str, float]]:
        """Cluster short horizontal stall dividers by row across calibration frames."""
        height, width = masks[0].shape
        segments = []
        min_length = max(20, int(width * .035))
        for mask in masks:
            lines = cv2.HoughLinesP(
                mask, 1, np.pi / 360, max(12, int(min_length * .35)),
                minLineLength=min_length, maxLineGap=max(8, int(width * .02)),
            )
            if lines is None:
                continue
            for x1, y1, x2, y2 in lines.reshape(-1, 4):
                dx, dy = float(x2 - x1), float(y2 - y1)
                if abs(dx) < min_length or abs(dy) > max(4., abs(dx) * .14):
                    continue
                segments.append({
                    "y": (float(y1) + float(y2)) * .5,
                    "x_min": float(min(x1, x2)),
                    "x_max": float(max(x1, x2)),
                    "support": float(np.hypot(dx, dy)),
                })
        groups: list[list[dict[str, float]]] = []
        for segment in sorted(segments, key=lambda item: item["y"]):
            group = next((g for g in reversed(groups)
                          if abs(g[0]["y"] - segment["y"]) <= max(5., height * .018)), None)
            if group is None:
                groups.append([segment])
            else:
                group.append(segment)
        rungs = []
        for group in groups:
            total = sum(item["support"] for item in group)
            rungs.append({
                "y": float(np.average([item["y"] for item in group],
                                      weights=[item["support"] for item in group])),
                "x_min": min(item["x_min"] for item in group),
                "x_max": max(item["x_max"] for item in group),
                "support": total,
            })
        return rungs

    def _horizontal_bays(
        self, dividers: list[dict[str, float]], rungs: list[dict[str, float]],
        height: int, width: int,
    ) -> list[np.ndarray]:
        """Build grid-like side-by-side stalls from spine and rung lines."""
        if len(dividers) < 2 or len(rungs) < 2:
            return []
        ref_y = height * .5
        dividers = sorted(dividers,
                          key=lambda line: line["intercept"] + line["slope"] * ref_y)
        rungs = sorted(rungs, key=lambda item: item["y"])
        min_width = max(12., width * PARKING_SLOT_MIN_WIDTH_RATIO)
        bays = []
        for left, right in zip(dividers, dividers[1:]):
            for first, second in zip(rungs, rungs[1:]):
                y0, y1 = first["y"], second["y"]
                row_height = y1 - y0
                if row_height < height * .045 or row_height > height * .30:
                    continue
                lx0 = left["intercept"] + left["slope"] * y0
                rx0 = right["intercept"] + right["slope"] * y0
                lx1 = left["intercept"] + left["slope"] * y1
                rx1 = right["intercept"] + right["slope"] * y1
                bay_width = (rx0 - lx0 + rx1 - lx1) * .5
                if not min_width <= bay_width <= width * .30:
                    continue
                # A horizontal rung must provide visible evidence over at
                # least part of the candidate bay; a missing rung can still
                # be inferred when both neighboring rows are well supported.
                visible = any(
                    rung["x_max"] >= min(lx0, lx1) - bay_width * .15
                    and rung["x_min"] <= max(rx0, rx1) + bay_width * .15
                    for rung in (first, second)
                )
                if not visible:
                    continue
                polygon = np.rint([[lx0, y0], [rx0, y0], [rx1, y1], [lx1, y1]]).astype(np.int32)
                polygon[:, 0] = np.clip(polygon[:, 0], 0, width - 1)
                polygon[:, 1] = np.clip(polygon[:, 1], 0, height - 1)
                area = abs(float(cv2.contourArea(polygon)))
                if width * height * .0015 <= area <= width * height * .10:
                    bays.append(polygon)
        # A grid cell is emitted once even if multiple Hough fragments map to it.
        unique: dict[tuple[int, int, int, int], np.ndarray] = {}
        for polygon in bays:
            x1, y1 = polygon.min(axis=0)
            x2, y2 = polygon.max(axis=0)
            unique[(int(x1), int(y1), int(x2), int(y2))] = polygon
        return sorted(unique.values(), key=lambda p: (int(p[:, 1].mean()), int(p[:, 0].mean())))

    def detect_slots_from_frames(self, frames: list[np.ndarray]) -> list[dict[str, Any]]:
        if not frames:
            return []
        h, w = frames[0].shape[:2]
        if any(frame.shape[:2] != (h, w) for frame in frames):
            return []
        masks = [self._paint_mask(frame) for frame in frames]
        dividers = self._find_dividers(masks)
        if len(dividers) < 2:
            return []
        rungs = self._horizontal_rungs(masks)
        grid_bays = self._horizontal_bays(dividers, rungs, h, w)
        # Prefer reconstructed cells when both spine and transverse bay marks
        # form a credible grid; otherwise keep full-depth vertical-row bays.
        if len(grid_bays) >= 2:
            return [
                {"slot_id": f"{self.slot_id_prefix}{i:02d}",
                 "compatible_vehicle_type": "Any", "points": polygon}
                for i, polygon in enumerate(grid_bays, start=1)
            ]
        ref_y = h * .5
        top = float(np.percentile([line["y_min"] for line in dividers], 75))
        bottom = float(np.percentile([line["y_max"] for line in dividers], 25))
        left_x = min(line["intercept"] + line["slope"] * ref_y for line in dividers)
        right_x = max(line["intercept"] + line["slope"] * ref_y for line in dividers)
        markers = self._horizontal_markers(masks, left_x, right_x)
        span = max(bottom - top, 1.)
        top_candidates = [y for y in markers if top - .2*span <= y <= top + .3*span]
        bottom_candidates = [y for y in markers if bottom - .3*span <= y <= bottom + .2*span]
        if top_candidates:
            top = min(top_candidates, key=lambda y: abs(y - top))
        if bottom_candidates:
            bottom = min(bottom_candidates, key=lambda y: abs(y - bottom))
        if bottom - top < h * .15:
            top = float(np.percentile([line["y_min"] for line in dividers], 75))
            bottom = float(np.percentile([line["y_max"] for line in dividers], 25))

        # A clipped first/last stall is inferred only if visible divider lines
        # sit close to each image edge and both resulting bays are plausible.
        first_x = dividers[0]["intercept"] + dividers[0]["slope"] * ref_y
        last_x = dividers[-1]["intercept"] + dividers[-1]["slope"] * ref_y
        min_width = max(12., w * PARKING_SLOT_MIN_WIDTH_RATIO)
        if (first_x <= w*.18 and last_x >= w*.80
                and min_width <= first_x <= w*.28
                and min_width <= w-1-last_x <= w*.28):
            dividers = [
                {"slope": 0., "intercept": 0., "y_min": top, "y_max": bottom, "support": 0.},
                *dividers,
                {"slope": 0., "intercept": float(w-1), "y_min": top, "y_max": bottom, "support": 0.},
            ]

        bays = []
        for left, right in zip(dividers, dividers[1:]):
            lx0 = left["intercept"] + left["slope"] * top
            rx0 = right["intercept"] + right["slope"] * top
            lx1 = left["intercept"] + left["slope"] * bottom
            rx1 = right["intercept"] + right["slope"] * bottom
            bw0, bw1 = rx0-lx0, rx1-lx1
            if not (min_width <= bw0 <= w*.30 and min_width <= bw1 <= w*.30):
                continue
            if min(bw0, bw1) / max(bw0, bw1) < .42:
                continue
            polygon = np.rint([[lx0, top], [rx0, top], [rx1, bottom], [lx1, bottom]]).astype(np.int32)
            polygon[:, 0] = np.clip(polygon[:, 0], 0, w-1)
            polygon[:, 1] = np.clip(polygon[:, 1], 0, h-1)
            area = abs(float(cv2.contourArea(polygon)))
            if w*h*.003 <= area <= w*h*.35:
                bays.append(polygon)
        return [
            {"slot_id": f"{self.slot_id_prefix}{i:02d}",
             "compatible_vehicle_type": "Any", "points": polygon}
            for i, polygon in enumerate(bays, start=1)
        ]


def detect_parking_slots_from_frames(
    frames: list[np.ndarray], slot_id_prefix: str = "SLOT-"
) -> list[dict[str, Any]]:
    return ParkingLineDetector(slot_id_prefix).detect_slots_from_frames(frames)


def detect_parking_slots_from_video(
    source_path: str | Path,
    width: int,
    height: int,
    num_sample_frames: int = 9,
    start_frame: int = 0,
    end_frame: int | None = None,
) -> list[dict[str, Any]]:
    """Calibrate one camera scene using frames sampled only within that scene."""
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        return []
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    start = min(max(0, int(start_frame)), max(total-1, 0))
    end = min(max(start+1, end_frame if end_frame is not None else total), total)
    positions = np.unique(np.linspace(start, max(start, end-1), max(2, num_sample_frames)).astype(int))
    frames = []
    for index in positions:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok and frame is not None:
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            frames.append(frame)
    capture.release()
    if frames:
        try:
            from config import VEHICLE_CLASSES, YOLO_CONFIDENCE, YOLO_IMAGE_SIZE
            from modules.vehicle_tracking import get_model
            model = get_model()
            inpainted = []
            for frame in frames:
                result = model.predict(frame, classes=list(VEHICLE_CLASSES), conf=YOLO_CONFIDENCE,
                                       imgsz=YOLO_IMAGE_SIZE, verbose=False)[0]
                mask = np.zeros((height, width), dtype=np.uint8)
                boxes = getattr(result, "boxes", None)
                if boxes is not None:
                    for box in boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        px, py = max(4, int((x2-x1)*.025)), max(4, int((y2-y1)*.025))
                        cv2.rectangle(mask, (max(0,x1-px), max(0,y1-py)),
                                      (min(width-1,x2+px), min(height-1,y2+py)), 255, cv2.FILLED)
                inpainted.append(cv2.inpaint(frame, mask, 9, cv2.INPAINT_TELEA)
                                 if cv2.countNonZero(mask) else frame)
            frames = inpainted
        except Exception:
            pass
    return detect_parking_slots_from_frames(frames)


def detect_video_scene_boundaries(
    source_path: str | Path,
    sample_interval_seconds: float = .5,
    min_scene_seconds: float = 1.5,
    cut_threshold: float = .42,
) -> list[int]:
    """Detect hard cuts using sampled grayscale histogram and image changes."""
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        capture.release()
        return [0]
    fps, total = float(capture.get(cv2.CAP_PROP_FPS)), int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.
    if total <= 0:
        capture.release()
        return [0]
    step = max(1, round(fps * max(sample_interval_seconds, .1)))
    min_gap = max(step, round(fps * max(min_scene_seconds, .1)))
    boundaries, previous, last_cut = [0], None, 0
    index = 0
    ok, frame = capture.read()
    # Decode sequentially and inspect only periodic samples. Seeking repeatedly
    # in inter-frame codecs can make layout calibration much slower than the
    # actual analysis and may return a nearby keyframe instead of the request.
    while ok:
        if index % step == 0:
            thumb = cv2.resize(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY),
                (64, 64), interpolation=cv2.INTER_AREA,
            )
            hist = cv2.calcHist([thumb], [0], None, [32], [0, 256])
            cv2.normalize(hist, hist, alpha=1., norm_type=cv2.NORM_L1)
            if previous is not None and index - last_cut >= min_gap:
                prev_thumb, prev_hist = previous
                hdiff = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA))
                pdiff = float(np.mean(cv2.absdiff(prev_thumb, thumb))) / 255.
                if .65 * hdiff + .35 * min(2 * pdiff, 1.) >= cut_threshold:
                    boundaries.append(index)
                    last_cut = index
            previous = thumb, hist
        index += 1
        ok, frame = capture.read()
    capture.release()
    return boundaries
