"""Decode parking-slot QR codes from uploaded images or camera frames."""

from pathlib import Path

import cv2
import numpy as np

from modules.qr_generator import unwrap_slot_qr_payload


def scan_qr_values(image: np.ndarray) -> list[str]:
    """Decode all QR payloads; callers must validate the decoded value."""
    detector = cv2.QRCodeDetector()
    decoded: list[str] = []
    try:
        text, _, _ = detector.detectAndDecode(image)
        if text:
            decoded.append(text.strip())
    except cv2.error:
        pass
    try:
        from pyzbar.pyzbar import decode

        decoded.extend(item.data.decode("utf-8").strip() for item in decode(image))
    except (ImportError, OSError):
        # OpenCV decoding remains available when the optional system zbar library is absent.
        pass
    return list(dict.fromkeys(value for value in decoded if value))


def scan_qr_image(image: np.ndarray) -> list[str]:
    """Decode only signed slot identities that reference active database rows."""
    decoded = []
    for value in scan_qr_values(image):
        try:
            decoded.append(unwrap_slot_qr_payload(value))
        except ValueError:
            continue
    return list(dict.fromkeys(decoded))


def scan_qr_file(path: Path | str) -> list[str]:
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("The uploaded file could not be read as an image.")
    return scan_qr_image(image)


def scan_qr_camera(camera_index: int = 0, timeout_seconds: int = 20) -> str:
    import time

    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError("Could not open a webcam. Check the camera and permissions.")
    deadline = time.monotonic() + timeout_seconds
    try:
        while time.monotonic() < deadline:
            ok, frame = capture.read()
            if not ok:
                continue
            matches = scan_qr_image(frame)
            if matches:
                return matches[0]
            cv2.waitKey(1)
    finally:
        capture.release()
    raise TimeoutError("No configured parking-slot QR code was found before timeout.")


def scan_access_qr_camera(camera_index: int = 0, timeout_seconds: int = 30) -> str:
    """Automatically decode a booking pass from successive live camera frames."""
    import time

    capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError("Could not open a webcam. Check the camera and permissions.")
    deadline = time.monotonic() + timeout_seconds
    try:
        while time.monotonic() < deadline:
            ok, frame = capture.read()
            if not ok or frame is None:
                time.sleep(0.03)
                continue
            for payload in scan_qr_values(frame):
                # Slot labels share the scanner but are not booking passes.
                if not payload.startswith("s1."):
                    return payload
            cv2.waitKey(1)
    finally:
        capture.release()
    raise TimeoutError("No booking access QR was detected before timeout.")
