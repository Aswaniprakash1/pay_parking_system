"""Registration service used by the booking form."""

from modules.database import database
from utils.validators import validate_registration


def register_user_and_vehicle(
    name: str, phone: str, registration: str, vehicle_type: str
) -> tuple[int, int]:
    validate_registration(name, phone, registration, vehicle_type)
    return database.register_user_vehicle(name, phone, registration, vehicle_type)
