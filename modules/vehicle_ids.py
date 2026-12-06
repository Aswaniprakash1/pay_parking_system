"""Separate human-facing vehicle IDs from parking-slot identifiers."""

from __future__ import annotations


def display_vehicle_id(track_id: int | str | None) -> str:
    if track_id is None:
        return "V—"
    return f"V{int(track_id):03d}"
