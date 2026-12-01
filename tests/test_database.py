import sqlite3

from src.db import init_db, insert_event, list_events, update_status


def test_event_is_inserted_and_updated(tmp_path):
    database = tmp_path / "events.db"
    init_db(database)
    event_id = insert_event(
        {
            "event_type": "no_helmet",
            "timestamp": "2026-12-01T09:30:12",
            "video_time_s": 12.5,
            "source": "test.mp4",
            "zone_id": "red_1",
            "priority": "high",
            "confidence": 0.91,
            "track_id": 4,
            "image_path": "snapshots/event_1.jpg",
            "status": "new",
        },
        database,
    )

    assert event_id == 1
    update_status(event_id, "verified", "Human confirmed", database)
    events = list_events(status="verified", zone="red_1", path=database)
    assert len(events) == 1
    assert events[0]["comment"] == "Human confirmed"


def test_event_schema_columns(tmp_path):
    database = tmp_path / "events.db"
    init_db(database)

    with sqlite3.connect(database) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(events)")}

    assert {
        "event_type",
        "timestamp",
        "video_time_s",
        "source",
        "zone_id",
        "priority",
        "confidence",
        "track_id",
        "image_path",
        "status",
    } <= columns


def test_insert_event_defaults_status_to_pending(tmp_path):
    database = tmp_path / "events.db"
    insert_event(
        {
            "event_type": "zone_intrusion",
            "timestamp": "2026-12-01T09:30:12",
            "priority": "high",
        },
        database,
    )

    events = list_events(path=database)
    assert events[0]["status"] == "pending"
