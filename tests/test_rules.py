from src import rules
from src.rules import SafetyRules, has_helmet


def test_helmet_is_associated_with_person_head_area():
    person = (100, 100, 200, 400)
    helmet = (125, 110, 175, 160)
    assert has_helmet(person, [helmet])


def test_helmet_outside_person_head_area_is_rejected():
    person = (100, 100, 200, 400)
    helmet = (125, 300, 175, 350)
    assert not has_helmet(person, [helmet])


def test_safety_event_starts_pending(tmp_path, monkeypatch):
    inserted_events = []
    monkeypatch.setattr(
        rules,
        "insert_event",
        lambda event, path: inserted_events.append(event) or 1,
    )
    safety_rules = SafetyRules(
        tmp_path / "events.db",
        consecutive_frames=1,
        cooldown_seconds=0,
    )

    event_id = safety_rules.evaluate(
        person_box=(100, 100, 200, 400),
        track_id=1,
        zone={"id": "orange_1", "level": "orange", "required_ppe": ["helmet"]},
        confidence=0.9,
        source="test.mp4",
        video_time_s=1.0,
        image_path="",
        helmet_boxes=[],
        config={"priority_by_level": {"orange": "medium"}},
    )

    assert event_id == 1
    assert inserted_events[0]["status"] == "pending"
