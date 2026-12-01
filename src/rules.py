from datetime import datetime, timezone
from pathlib import Path

from .db import insert_event


def iso_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def has_helmet(person_box: tuple, helmet_boxes: list[tuple], head_ratio: float = 0.30) -> bool:
    x1, y1, x2, y2 = person_box
    head_bottom = y1 + head_ratio * (y2 - y1)
    for hx1, hy1, hx2, hy2 in helmet_boxes:
        center_x = (hx1 + hx2) / 2
        center_y = (hy1 + hy2) / 2
        if x1 <= center_x <= x2 and y1 <= center_y <= head_bottom:
            return True
    return False


class SafetyRules:
    def __init__(
        self,
        db_path: str | Path = "events.db",
        consecutive_frames: int = 30,
        cooldown_seconds: float = 30.0,
    ) -> None:
        self.db_path = str(db_path)
        self.consecutive_frames = consecutive_frames
        self.cooldown_seconds = cooldown_seconds
        self.counters = {}
        self.last_emitted = {}

    def evaluate(
        self,
        person_box: tuple,
        track_id: int,
        zone: dict,
        confidence: float,
        source: str,
        video_time_s: float,
        image_path: str,
        helmet_boxes: list[tuple],
        config: dict,
    ) -> int | None:
        key = (track_id, zone["id"])
        violated = False
        event_type = None

        if helmet := zone.get("required_ppe"):
            if "helmet" in helmet and not has_helmet(person_box, helmet_boxes):
                violated = True
                event_type = "no_helmet"
        if zone.get("restricted"):
            violated = True
            event_type = "zone_intrusion"

        if not violated:
            self.counters.pop(key, None)
            return None

        counter_key = (track_id, event_type, zone["id"])
        self.counters[counter_key] = self.counters.get(counter_key, 0) + 1
        if self.counters[counter_key] < self.consecutive_frames:
            return None

        elapsed = video_time_s - self.last_emitted.get(counter_key, -float("inf"))
        if elapsed < self.cooldown_seconds:
            return None

        priority = config["priority_by_level"][zone["level"]]
        event_id = insert_event(
            {
                "event_type": event_type,
                "timestamp": iso_timestamp(),
                "video_time_s": video_time_s,
                "source": source,
                "zone_id": zone["id"],
                "priority": priority,
                "confidence": confidence,
                "track_id": track_id,
                "image_path": image_path,
                "status": "pending",
            },
            self.db_path,
        )
        self.last_emitted[counter_key] = video_time_s
        self.counters[counter_key] = 0
        return event_id
