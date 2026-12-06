"""Application configuration and project paths."""

import os
from pathlib import Path
from zoneinfo import ZoneInfo
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=False)
DATA_DIR = BASE_DIR / "data"

# Ensure Ultralytics settings and cache are local to workspace
os.environ.setdefault("YOLO_CONFIG_DIR", str(DATA_DIR / ".ultralytics"))
DATABASE_PATH = Path(os.getenv("PARKAI_DATABASE_PATH", str(DATA_DIR / "parking.db"))).expanduser().resolve()
SLOTS_CONFIG_PATH = DATA_DIR / "parking_slots.json"
QR_CODES_DIR = DATA_DIR / "qr_codes"
UPLOADS_DIR = DATA_DIR / "uploads"
OUTPUTS_DIR = DATA_DIR / "outputs"
ALERTS_DIR = DATA_DIR / "alerts"
MODELS_DIR = DATA_DIR / "models"
PARKING_REFERENCE_DIR = DATA_DIR / "parking_reference"
PARKING_OCCUPANCY_MODEL = MODELS_DIR / "parking_model.p"
TIMEZONE_NAME = "Asia/Kolkata"
APP_TIMEZONE = ZoneInfo(TIMEZONE_NAME)
ARGUS_VEHICLE_WEIGHTS = MODELS_DIR / "argus_yolo11l_1280.pt"
YOLO11N_VEHICLE_WEIGHTS = BASE_DIR / "yolo11n.pt"
VEHICLE_MODEL = os.getenv("VEHICLE_MODEL", "").strip() or str(YOLO11N_VEHICLE_WEIGHTS)
VEHICLE_MODEL_CONFIGURED = True
YOLO_MODEL = VEHICLE_MODEL
YOLO_CONFIDENCE = float(os.getenv("YOLO_CONFIDENCE", "0.15"))
YOLO_NMS_IOU = 0.45
YOLO_IMAGE_SIZE = 1280
VIDEO_PREVIEW_FPS = max(1, int(os.getenv("VIDEO_PREVIEW_FPS", "4")))
# Slot tolerance is a fraction of sqrt(slot area); adjacent-slot tolerance
# and minimum lower-box contact overlap are ratios in [0, 1].
PARKING_SLOT_TOLERANCE = float(os.getenv("PARKING_SLOT_TOLERANCE", "0.08"))
PARKING_SLOT_OVERLAP_TOLERANCE = float(
    os.getenv("PARKING_SLOT_OVERLAP_TOLERANCE", "0.25")
)
PARKING_SLOT_MIN_CONTACT_OVERLAP = float(
    os.getenv("PARKING_SLOT_MIN_CONTACT_OVERLAP", "0.45")
)
PARKING_LINE_BRIGHTNESS_THRESHOLD = max(80, int(os.getenv("PARKING_LINE_BRIGHTNESS_THRESHOLD", "145")))
PARKING_LINE_SATURATION_MAX = min(255, int(os.getenv("PARKING_LINE_SATURATION_MAX", "145")))
PARKING_LINE_MIN_SUPPORT_RATIO = min(0.8, max(0.01, float(os.getenv("PARKING_LINE_MIN_SUPPORT_RATIO", "0.15"))))
# Divider lines are fitted as x(y), so allow perspective skew while still
# rejecting near-horizontal road paint.  A fixed near-zero default only works
# for a narrow, almost orthogonal camera view.
PARKING_LINE_MAX_SKEW = min(0.8, max(0.02, float(os.getenv("PARKING_LINE_MAX_SKEW", "0.8"))))
PARKING_SLOT_MIN_WIDTH_RATIO = min(0.25, max(0.02, float(os.getenv("PARKING_SLOT_MIN_WIDTH_RATIO", "0.075"))))
# COCO vehicle classes used by the configured YOLO11n checkpoint.
VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
# Duration based demo fee: ₹50 per started 30-minute block, capped at ₹1,000.
DEMO_RATE_PER_HALF_HOUR_MINOR = 5000
DEMO_MAX_BOOKING_AMOUNT_MINOR = 100000
PARKING_CURRENCY = "INR"
ADMIN_NOTIFICATION_PHONE = os.getenv("ADMIN_NOTIFICATION_PHONE", "+919037176927").strip()
PARKAI_EMERGENCY_PHONE = os.getenv("PARKAI_EMERGENCY_PHONE", "9037176927").strip()
PARKAI_ADMIN_USERNAME = os.getenv("PARKAI_ADMIN_USERNAME", "admin").strip()
PARKAI_ADMIN_PASSWORD = os.getenv("PARKAI_ADMIN_PASSWORD", "")
PARKAI_ADMIN_PHONE = os.getenv("PARKAI_ADMIN_PHONE", PARKAI_EMERGENCY_PHONE).strip()
PARKAI_SESSION_SECRET = os.getenv("PARKAI_SESSION_SECRET", "").strip()
QR_SIGNING_SECRET = os.getenv(
    "QR_SIGNING_SECRET", ""
)
NOTIFICATION_POLL_SECONDS = max(5, int(os.getenv("NOTIFICATION_POLL_SECONDS", "30")))
EXPIRING_SOON_MINUTES = max(1, int(os.getenv("EXPIRING_SOON_MINUTES", "15")))
try:
    REMINDER_OFFSETS_MINUTES = tuple(
        sorted({int(value.strip()) for value in os.getenv("REMINDER_OFFSETS_MINUTES", "15,5").split(",")
                if int(value.strip()) > 0}, reverse=True)
    ) or (30, 10, 5)
except ValueError:
    REMINDER_OFFSETS_MINUTES = (30, 10, 5)

for directory in (
    DATA_DIR, QR_CODES_DIR, UPLOADS_DIR, OUTPUTS_DIR, ALERTS_DIR, MODELS_DIR,
    PARKING_REFERENCE_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
