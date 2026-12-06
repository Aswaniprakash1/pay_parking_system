"""Run ParkAI expiry and SMS/WhatsApp jobs outside the Streamlit UI process."""

import logging
import time

from config import NOTIFICATION_POLL_SECONDS
from modules.database import database
from modules.notification_service import process_due_notification_jobs


def run_forever() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info("ParkAI notification worker started (polling every %s seconds)", NOTIFICATION_POLL_SECONDS)
    while True:
        try:
            expired = database.expire_bookings()
            outcomes = process_due_notification_jobs(database)
            if expired or outcomes:
                logging.info("Expired bookings=%d notification jobs=%s", len(expired), outcomes)
        except Exception:
            logging.exception("Notification worker iteration failed")
        time.sleep(NOTIFICATION_POLL_SECONDS)


if __name__ == "__main__":
    try:
        run_forever()
    except KeyboardInterrupt:
        logging.info("ParkAI notification worker stopped")
