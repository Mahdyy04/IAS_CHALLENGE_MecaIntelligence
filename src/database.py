"""Backward-compatible alias for the shared event database contract."""

from .db import init_db, insert_event, list_events, update_status

__all__ = ["init_db", "insert_event", "list_events", "update_status"]
