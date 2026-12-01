from datetime import datetime, timezone
from pathlib import Path

from .db import insert_event


def iso_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def has_box_in_head(person_box: tuple, boxes: list[tuple], head_ratio: float = 0.30) -> bool:
    x1, y1, x2, y2 = person_box
    head_bottom = y1 + head_ratio * (y2 - y1)
    for bx1, by1, bx2, by2 in boxes:
        center_x = (bx1 + bx2) / 2
        center_y = (by1 + by2) / 2
        if x1 <= center_x <= x2 and y1 <= center_y <= head_bottom:
            return True
    return False


def has_helmet(person_box: tuple, helmet_boxes: list[tuple], head_ratio: float = 0.30) -> bool:
    return has_box_in_head(person_box, helmet_boxes, head_ratio=head_ratio)


class SafetyRules:
    EVENT_TYPES = ("no_helmet", "zone_intrusion")

    def __init__(
        self,
        db_path: str | Path = "events.db",
        consecutive_frames: int = 30,
        cooldown_seconds: float = 30.0,
    ) -> None:
        self.db_path = str(db_path)
        self.consecutive_frames = consecutive_frames
        self.cooldown_seconds = cooldown_seconds
        self.counters: dict[tuple[int, str, str], int] = {}
        self.last_emitted: dict[tuple[int, str, str], float] = {}
        self.last_zone: dict[int, str] = {}

    def _reset_zone_counters(self, track_id: int, zone_id: str, keep: str | None = None) -> None:
        for ev_type in self.EVENT_TYPES:
            if ev_type != keep:
                self.counters.pop((track_id, ev_type, zone_id), None)

    def get_active_states(self, video_time_s: float) -> list[dict]:
        """Return live debounce and cooldown state for real-time telemetry."""
        states: list[dict] = []
        keys = set(self.counters.keys()) | set(self.last_emitted.keys())
        for track_id, event_type, zone_id in sorted(keys):
            count = self.counters.get((track_id, event_type, zone_id), 0)
            last_t = self.last_emitted.get((track_id, event_type, zone_id))
            cooldown_rem = 0.0
            if last_t is not None:
                cooldown_rem = max(0.0, self.cooldown_seconds - (video_time_s - last_t))
            if count > 0 or cooldown_rem > 0.0:
                states.append(
                    {
                        "track_id": track_id,
                        "event_type": event_type,
                        "zone_id": zone_id,
                        "frames": count,
                        "threshold": self.consecutive_frames,
                        "cooldown_remaining_s": round(cooldown_rem, 1),
                    }
                )
        return states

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
        ppe_enabled: bool = True,
        no_helmet_boxes: list[tuple] | None = None,
    ) -> int | None:
        zone_id = zone["id"]
        previous_zone = self.last_zone.get(track_id)
        if previous_zone is not None and previous_zone != zone_id:
            self._reset_zone_counters(track_id, previous_zone)
        self.last_zone[track_id] = zone_id

        violated = False
        event_type: str | None = None

        if zone.get("restricted"):
            violated = True
            event_type = "zone_intrusion"
        elif ppe_enabled and (required_ppe := zone.get("required_ppe")):
            if "helmet" in required_ppe:
                explicit_missing = bool(
                    no_helmet_boxes and has_box_in_head(person_box, no_helmet_boxes)
                )
                if explicit_missing or not has_helmet(person_box, helmet_boxes):
                    violated = True
                    event_type = "no_helmet"

        self._reset_zone_counters(track_id, zone_id, keep=event_type if violated else None)
        if not violated or event_type is None:
            return None

        counter_key = (track_id, event_type, zone_id)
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
                "zone_id": zone_id,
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
