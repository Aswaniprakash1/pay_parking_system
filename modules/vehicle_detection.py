"""Vehicle detection entry points for still images and video sources."""

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from modules.vehicle_tracking import track_frame, video_frames


def detect_image(image: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:
    return track_frame(image, persist=False)


def detect_image_file(path: Path | str) -> tuple[np.ndarray, list[dict[str, Any]]]:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("Could not read the selected image.")
    return detect_image(image)


__all__ = ["detect_image", "detect_image_file", "video_frames"]
