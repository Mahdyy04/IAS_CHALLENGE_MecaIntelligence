import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Optional


SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    video_time_s REAL,
    source TEXT,
    zone_id TEXT,
    priority TEXT NOT NULL,
    confidence REAL,
    track_id INTEGER,
    image_path TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    status_updated TEXT,
    comment TEXT
);
"""


def init_db(path: str | Path = "events.db") -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    connection.commit()
    return connection


def insert_event(event: dict, path: str | Path = "events.db") -> int:
    required = ("event_type", "timestamp", "priority")
    missing = [field for field in required if field not in event]
    if missing:
        raise ValueError(f"Missing event fields: {', '.join(missing)}")

    columns = (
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
        "status_updated",
        "comment",
    )
    values = tuple(
        event.get("status", "pending") if column == "status" else event.get(column)
        for column in columns
    )
    with closing(init_db(path)) as connection:
        cursor = connection.execute(
            f"""
            INSERT INTO events ({", ".join(columns)})
            VALUES ({", ".join("?" for _ in columns)})
            """,
            values,
        )
        connection.commit()
        return int(cursor.lastrowid)


def list_events(
    status: Optional[str] = None,
    zone: Optional[str] = None,
    path: str | Path = "events.db",
) -> list[dict]:
    clauses = []
    values = []
    if status:
        clauses.append("status = ?")
        values.append(status)
    if zone:
        clauses.append("zone_id = ?")
        values.append(zone)

    query = "SELECT * FROM events"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id DESC"

    with closing(init_db(path)) as connection:
        return [dict(row) for row in connection.execute(query, values).fetchall()]


def update_status(
    event_id: int,
    new_status: str,
    comment: Optional[str] = None,
    path: str | Path = "events.db",
) -> None:
    allowed = {"pending", "new", "in_progress", "verified", "closed", "rejected"}
    if new_status not in allowed:
        raise ValueError(f"Invalid status: {new_status}")

    with closing(init_db(path)) as connection:
        connection.execute(
            """
            UPDATE events
            SET status = ?, status_updated = datetime('now'), comment = COALESCE(?, comment)
            WHERE id = ?
            """,
            (new_status, comment, event_id),
        )
        connection.commit()
