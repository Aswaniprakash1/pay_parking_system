# Smart Parking Project Guide

## Purpose

ParkAI is a local, single-facility prototype for parking reservations, payment-flow demonstrations, QR check-in, live occupancy, vehicle-class counts, camera-assisted parking validation, and expiry reminders. SQLite is the source of truth for bookings and operational records. The Streamlit interface is intended for a supervised demonstration and local development.

## Driver and operator workflows

1. A driver scans or uploads a static bay-label QR to select a bay, then enters contact and vehicle details, vehicle class, and a parking time window.
2. The app checks that the bay supports the selected vehicle class and that no active booking overlaps the requested window. Booking assignment is performed inside a SQLite write transaction.
3. The driver chooses an explicitly labeled successful or declined demo payment. Rates are per started hour and are configured in `config.py`. No card details are collected and no money is transferred.
4. On simulated success, the app records a payment, stores only the hash of a random access token, and displays a QR image containing the private token. A declined payment records no token and cancels the temporary booking.
5. At arrival, an operator or attendant scans the private pass in the Driver Entry Scan tab. The app verifies payment, time window, booking state, revocation/use state, and then changes the booking to occupied. A second scan is rejected.
6. Operators use Parking Slot Management to mark presence, cancel, renew, or release a booking. Renewal checks for time conflicts and reschedules pending reminders.
7. The full-size supplied parking view uses the 396 configured mask polygons in `data/parking_slots.json`, with QR/booking IDs `PARK-001` through `PARK-396`. Its mask was checked against the supplied video; the supplied occupancy classifier reported 269 occupied and 127 vacant. Uploaded-video analysis persists fresh occupancy to those IDs only when the verified full-size mask aligns. A separate cropped view has its own 14-slot geometry and does not overwrite the 396-slot facility map. Vehicle matching uses the bottom-center and lower ground-contact band of the YOLO box, a small configurable boundary tolerance, and a neighboring-bay overlap check. Unmatched vehicles in inferred layouts remain unverified instead of being reported as confirmed violations. High-confidence matching detections are stored as verified events. Wrong-bay, expired, unassigned, and low-confidence detections are stored for operator review. Plate identity is not recognized, so a class-and-bay match is not proof that the exact registered vehicle is present. Review decisions require a reason and are retained in the event record.

Parking geometry thresholds can be adjusted through `PARKING_SLOT_TOLERANCE`, `PARKING_SLOT_OVERLAP_TOLERANCE`, and `PARKING_SLOT_MIN_CONTACT_OVERLAP` in `.env`. The defaults are intended for small camera-coordinate error while still catching a vehicle whose ground-contact area intrudes into an adjacent bay.

## Expiry reminders

Drivers can choose no reminders, SMS, or WhatsApp and must confirm the destination phone number and opt-in. The app schedules reminders 30, 10, and 5 minutes before expiry when each time remains in the future. Job status is stored in SQLite and sending is claimed transactionally to suppress duplicate sends across refreshes. Provider failures retry at most twice after the original attempt, with bounded delays; permanent failure appears in the notification history.

With blank Twilio settings, due jobs are marked `simulated`; no message leaves the machine. SMS uses `TWILIO_ACCOUNT_SID`, `TWILIO_AUTH_TOKEN`, and `TWILIO_FROM`. WhatsApp also requires `TWILIO_WHATSAPP_CONTENT_SID` for an approved template. Template variables are driver name, bay, local expiry time, and reminder offset. The worker runs on Streamlit's 60-second refresh, so the app needs to stay open for reminders to send.

The phone confirmation in this prototype is a user attestation, not an OTP verification. Production messaging requires a verified-number flow, provider webhook validation, real opt-out handling, and region-specific consent/legal review.

## Data model

SQLite tables are created by `modules/database.py` at startup:

- `Users`, `Vehicles`, and `Parking_Slots` hold driver contact, vehicle class, bay compatibility, and layout geometry.
- `Parking_Bookings` stores assigned bay, time range, check-in state, and lifecycle status.
- `Payments` stores the demo provider, amount in minor currency units, currency, result, and idempotency key. It never stores payment credentials.
- `Booking_Access_Tokens` stores a SHA-256 token hash, validity range, revocation time, and one-time-use time. The raw value is only shown to the booking session that generated it.
- `Notification_Preferences` stores channel consent and phone confirmation. `Notification_Jobs` stores offset, schedule, status, attempts, provider ID, and a safe error summary.
- `Parking_Alerts` stores end-of-session alerts. `Parking_Detection_Events` stores camera result metadata and operator resolution without retaining video frames or plate imagery in this table.
- `Notification_Logs` remains for older expiry delivery records.

Existing `data/parking.db` files are retained. New tables are added with `CREATE TABLE IF NOT EXISTS`; no booking history is deleted.

## Internal service/API outline

This prototype exposes Streamlit pages and Python service methods, not an external REST API. Core operations are:

- `ParkingDatabase.create_booking(...)`: validate vehicle/bay compatibility and reject overlapping active reservations transactionally.
- `ParkingDatabase.complete_demo_payment(...)`: record one idempotent demo payment; on success issue a one-time token and optional reminder jobs; on decline cancel the booking.
- `ParkingDatabase.checkin_access_token(token)`: hash and validate the private token, enforce payment and time checks, consume once, and mark the booking occupied.
- `ParkingDatabase.renew_booking(...)`, `cancel_booking(...)`, and `release_booking(...)`: manage an assigned session and update reminder work.
- `process_due_notification_jobs(...)`: claim due jobs and use a simulated-delivery or Twilio adapter.
- `ParkingDatabase.save_detection_events(...)` and `resolve_detection_event(...)`: store detector findings and auditable operator outcomes.

No public payment webhook, camera-device endpoint, or messaging delivery-receipt webhook is implemented in the Streamlit prototype.

## Setup and operation

See the root `README.md` for the Windows PowerShell setup. In short, activate the existing virtual environment, install `requirements.txt`, copy `.env.example` to `.env` if needed, and run `streamlit run app.py`. The webcam and real-time worker run on the computer where Streamlit is running.

The database and generated files are under `data/`. Do not put production secrets into source files or commit `.env`. Demo bookings created during manual use are stored in the local SQLite database; tests use temporary databases.

## Production gaps and limits

The prototype does not yet provide user authentication, role/facility authorization, OTP phone verification, real payment processing/refunds, payment webhooks, gate-controller integration, device-authenticated camera events, delivery-receipt webhooks, or a durable background worker that runs when Streamlit is closed. There is one facility and a static configurable bay map. Video detection can misclassify vehicles and parking alignment; uncertain results remain operator review cases. Do not deploy this prototype as a public parking or payment service until these controls and applicable privacy, retention, and signage rules are implemented and reviewed.

## Verification

Focused database, QR, camera, vehicle-tracking, and notification tests:

```powershell
.\venv\Scripts\python.exe -m pytest -q
```

The tests use mock detection and temporary SQLite databases. They do not certify real payment providers, Twilio accounts, cameras, gate hardware, or production security.
