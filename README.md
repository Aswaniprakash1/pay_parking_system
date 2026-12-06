<<<<<<< HEAD
# AI Smart Parking Management System

A Streamlit parking-management application with SQLite-backed bookings, slot QR codes,
expiry alerts, optional Twilio messaging, and YOLO11n + ByteTrack
vehicle inference. The project is self-contained in this folder and does not change
any other project.

## Requirements

- Windows 10/11 and Python 3.10 or later (Python 3.11 recommended).
- A webcam is optional and is opened by OpenCV on the computer running Streamlit
  (Windows uses DirectShow). Close other camera applications before starting ParkAI.
- Uploaded-video detection uses the project's `yolo11n.pt` weights, ByteTrack,
  and per-frame inference. The live preview updates while analysis runs; vehicle
  boxes are drawn each frame and text labels are limited to reduce overlap.
  PyTorch and Ultralytics are required; missing weights fail clearly
  rather than silently loading a different model.
- QR image decoding uses OpenCV. `pyzbar` is included as an additional decoder; it
  may require the native ZBar runtime on Windows, but OpenCV decoding remains available.
- Twilio SMS/WhatsApp credentials are optional.

## Set up in VS Code PowerShell

Open this project folder in VS Code, then open a PowerShell terminal. This folder
already has a `venv` directory. Run its Python explicitly:

```powershell
cd "C:\Users\A D M I N\Desktop\pay_parking_system"
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
.\venv\Scripts\python.exe -m streamlit run app.py
```

These commands use the project venv directly, so they cannot accidentally start Streamlit from a different Python installation. Open the local URL printed by Streamlit. SQLite creates `data\parking.db` on the first launch.

Start the optional local JSON API in another PowerShell terminal:

```powershell
cd "C:\Users\A D M I N\Desktop\pay_parking_system"
.\venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8765
```

Run the persistent expiry and SMS/WhatsApp worker in a third terminal:

```powershell
cd "C:\Users\A D M I N\Desktop\pay_parking_system"
.\venv\Scripts\python.exe notification_worker.py
```

If you delete the existing `venv`, recreate it with `py -3.11 -m venv venv`
before activating it.

## Using the application

1. Open **QR Code Scanner & Parking Booking** to download slot labels or scan one from an uploaded
   image, device camera, or server-connected webcam. A slot QR selects a bay; it is
   not an entry credential.
2. In **Register, pay & book**, enter customer details and optional email, choose an
   automatic compatible-bay assignment or scanned bay, select a demo method (UPI,
   debit card, credit card, or cash), and complete the clearly labeled demo payment. Successful demo payment
   issues a one-time private booking QR. A declined demo payment creates no access
   pass and releases the bay. No real money or card details are handled.
3. Use **Gate QR scan** to upload/capture a booking QR or run the connected gate
   webcam scanner. Select Entry to check in or Exit to check out. Entry passes are
   signed, validated against the booking, and single-use; exit uses the same pass
   and records its own scan event. Expired, unpaid, replayed, or wrong-bay scans are
   rejected and audited.
4. Manage, cancel or release bookings in **Parking Slot Management**. Paid extensions
   create a separate demo transaction; booking and QR expiry change only after success.
   Dashboard counts distinguish currently occupied bays from future reservations
   and show current occupied vehicle classes.
5. Drivers can opt into SMS or WhatsApp reminders when booking. The worker schedules
   pre-expiry reminders at the configured 15- and 5-minute offsets by default and one post-expiry message. Blank Twilio settings write **simulated**
   delivery to the durable attempt history. SMS requires Twilio credentials;
   WhatsApp also requires an approved content template. Keep `notification_worker.py`
   running for continuous background delivery; the UI also checks due jobs on refresh.
6. **Vehicle Detection** uses uploaded video only; it does not access a physical
   webcam or accept still images. Uploads are processed one frame at a time with
   YOLO11n and ByteTrack. The page shows the current processed
   frame and progress, then plays and downloads a separate annotated MP4 saved in
   `data/outputs`.
   Uploaded-video analysis runs in a session-persistent background job, so the
   UI keeps refreshing its live frame, progress, FPS, vehicle, and slot metrics;
   **Stop Processing** releases capture/encoder after the current frame and saves
   a playable partial file. The default detector stride is every frame. An
   inference runs on every source frame, with original dimensions retained in
   the output where practical. A recoverable processing error is logged with
   its frame number and that frame is written unannotated; repeated frame errors
   stop with the failing frame and exception. Progress reaches 100% only when
   the decoded frame count matches video metadata.
   ParkAI first checks the supplied parking masks against video aspect ratio and
   sampled boundary edges. The included full-size and crop masks match the
   supplied 1920×1080 and 380×452 clips. A mask that fails alignment is rejected;
   other views use automatic video-based polygon calibration. Empty/occupied
   states use the supplied SVC crop classifier with temporal smoothing, and a
   stationary YOLO/ByteTrack match can also confirm occupancy. Plate identity is
   not detected.
7. **Customer Details**, **Demo Payments**, and **SMS Management** show customer records,
   demo transaction reports, queued reminders, delivery attempts, and test-send status.
   **Admin Settings** shows timezone, reminder offsets, worker cadence, and provider readiness.
8. **Reports & Statistics** uses current SQLite records and Pandas/Matplotlib. Booking
   rows can be filtered by status, phone, bay, and registration; booking CSV and
   SMS/WhatsApp attempt CSV exports are available from the page and API.
   **Parking Exceptions** lets an operator review persisted camera findings with a
   reasoned confirmed/dismissed/corrected decision. Low-confidence detections are
   review cases; the system does not issue automatic penalties.
   **Wrong Parking History** lists confirmed findings with reason, source,
   timestamp, and detected bounding-box coordinates.

The 396 polygons in `data\parking_slots.json` come from the supplied 1920x1080
parking mask and are aligned to `PARK-001` through `PARK-396`. The project
verified that mask against the supplied full-size video and classified 269 bays
occupied and 127 vacant. A separate cropped camera view has its own 14-space
mask and does not update the 396-slot facility map. The prior eight rough
`SLOT-*` rows and original JSON are retained as archived history. Parking fit
tolerance can be tuned with the configured parking-fit values.
Automatic slot assignment runs in a SQLite write transaction, rejects another active booking for the same vehicle, checks overlapping reservations, skips fresh OCCUPIED observations, and keeps expired bays unavailable while the booked vehicle remains marked present. Live and verified full-view video observations older than two minutes are stale.
Detection counters are from actual processed inference sessions, not seeded values.

### Vehicle detection notes

Vehicle tracking remains separate from parking-space occupancy. The supplied
parking archive contains occupancy crops and masks, not vehicle bounding-box
annotations. The current detector can therefore return no vehicle tracks for
the overhead views; the application keeps the vehicle count separate from slot
counts and does not invent detections. A camera-specific detector requires
vehicle-box training data or compatible trained weights.

### Supplied parking dataset

`data\parking_reference` contains the two white-region masks. Their connected
regions form 396 full-scene slots and 14 crop-scene slots. The supplied
`data\models\parking_model.p` is a binary SVC occupancy classifier, not a vehicle
detector; ParkAI reads its numeric state with a restricted unpickler and NumPy.
The ZIP contains 6,090 labeled 15×15 parking crops (3,045 empty and 3,045
not_empty), but no YOLO vehicle boxes, so it supports occupancy-classifier
training rather than YOLO fine-tuning.

To optionally train and evaluate a new crop classifier, keep the extracted
`parking` dataset directory available and run:

```powershell
python -m pip install -r requirements-training.txt
python scripts/train_parking_classifier.py "C:\Users\A D M I N\Downloads\archive (1)\parking"
```

The script reports a stratified held-out classification report and writes a
separate `parking_model_retrained.p`; it does not replace the supplied model.

## Local API

The optional Starlette API uses the same SQLite booking and QR services. Its booking
route records a clearly marked **demo payment**; it does not charge a card or replace
a payment gateway. Example PowerShell request:

```powershell
Invoke-RestMethod http://127.0.0.1:8765/api/health
$body = @{ name='Test Driver'; phone='+919876543210'; registration_number='KL01AB1234'; vehicle_type='Car'; slot_id='PARK-001'; duration_hours=2; phone_confirmed=$true; notification_channel='sms' } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8765/api/bookings -ContentType 'application/json' -Body $body
```

Routes:

- `GET /api/health`
- `GET /api/bookings?status=Occupied&phone=...&from=YYYY-MM-DD&to=YYYY-MM-DD&slot=PARK-001&plate=...`
- `POST /api/bookings` with `name`, `phone`, `registration_number`, `vehicle_type`,
  `slot_id`, `duration_hours`, optional timezone-aware `start_time`, and optional
  reminder consent/channel. Successful demo payments retain the applied tariff snapshot.
- `POST /api/qr/scan` with `qr_payload` (or `image_base64` containing a captured
  camera frame), `direction` (`entry` or `exit`), and optional gate `slot_id`.
  Gate operations require an administrator bearer token. The Streamlit app does
  not expose a QR Code page or QR booking section. `GET /api/qr/history` is admin-only.
- `GET /api/reports/summary`, `GET /api/reports/bookings.csv`, and
  `GET /api/reports/sms.csv` (`/api/reports/notifications.csv` is an alias).
- `POST /api/notifications/process` triggers an operator-requested due-job pass.

API responses include a normalized `lifecycle_status`: `PENDING`, `ACTIVE`,
`CHECKED_IN`, `EXPIRING_SOON`, `EXPIRED`, `OVERSTAY`, `COMPLETED`, or `CANCELLED`.
The database keeps its existing status values (`Reserved`, `Occupied`, `Expired`,
`Completed`, `Cancelled`) for compatibility with the current Streamlit screens.

The API binds to `127.0.0.1`. Protected routes require a signed bearer token
obtained from `/api/auth/login`. Set a long random `PARKAI_SESSION_SECRET` in
`.env` before using API sessions. Payments are demo-only.

## Data and notifications

- `data\parking.db`: SQLite database. Startup keeps existing booking rows, archives superseded slots, and loads the current mask-derived slot geometry.
- `data\parking_slots.json`: 396 mask-derived slot IDs and polygon coordinates for the verified full-size camera view.
- `data\uploads\`: preserved uploads, browser-ready original previews, and
  annotated MP4 outputs.
- `data\models\`: notes about the externally downloaded model weights.
- `.env.example`: optional Twilio environment variable template.

To enable SMS or WhatsApp, copy `.env.example` to `.env`, provide Twilio credentials
and sender, and set `TWILIO_CHANNEL`. WhatsApp requires an approved Twilio Content
Template ID. Drivers must explicitly opt in. Tune warning offsets, the expiring-soon
window, and worker polling in Admin Settings or the .env file with
REMINDER_OFFSETS_MINUTES, EXPIRING_SOON_MINUTES, and NOTIFICATION_POLL_SECONDS.
Restart Streamlit and the worker after changing settings. Do not commit the .env file.

## Accounts, pricing, and backups

- Before first administrator login, set `PARKAI_ADMIN_PASSWORD` in `.env` to a
  unique password of at least 10 characters, set `PARKAI_SESSION_SECRET` to a random
  value, then restart Streamlit.
- New users can self-register. An administrator can provision accounts for existing
  customer records without deleting or replacing their bookings.
- Seed tariffs are ₹50 for 5–60 minutes and ₹100 for 61–90 minutes. Durations above
  90 minutes require an enabled tariff in Pricing Management. Confirmed bookings keep
  the tariff snapshot recorded at checkout.
- Online cancellation is limited to future, not-yet-occupied bookings. Refund records
  are simulated; no money is transferred.
- Admins can create a consistent database backup from the Database Backup page.
  Emergency alerts are recorded and SMS is simulated unless Twilio is configured.

This is a local single-facility prototype. Payments and refunds are simulated;
phone OTP verification, gate hardware, device webhooks, and scheduled backup/retention
controls are not connected. Review
`docs/PROJECT_GUIDE.md` before a production deployment; do not expose this demo
directly to the public internet.

## Run focused tests

```powershell
python -m unittest discover -s tests -v
```
=======
# pay_parking_system
>>>>>>> origin/main
