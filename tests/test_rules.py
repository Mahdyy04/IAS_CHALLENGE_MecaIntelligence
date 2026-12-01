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


def test_counter_resets_when_violation_is_not_consecutive(tmp_path):
    db = tmp_path / "events.db"
    safety_rules = SafetyRules(db, consecutive_frames=3, cooldown_seconds=0)
    zone = {"id": "orange_1", "level": "orange", "required_ppe": ["helmet"]}
    config = {"priority_by_level": {"orange": "medium"}}
    person = (100, 100, 200, 400)
    helmet = (125, 110, 175, 160)

    # 2 violating frames, then 1 compliant frame -> counter must reset
    assert safety_rules.evaluate(person, 1, zone, 0.9, "clip.mp4", 0.1, "", [], config) is None
    assert safety_rules.evaluate(person, 1, zone, 0.9, "clip.mp4", 0.2, "", [], config) is None
    assert safety_rules.evaluate(person, 1, zone, 0.9, "clip.mp4", 0.3, "", [helmet], config) is None
    # Next 2 violating frames should NOT emit yet (counter restarted at 0)
    assert safety_rules.evaluate(person, 1, zone, 0.9, "clip.mp4", 0.4, "", [], config) is None
    assert safety_rules.evaluate(person, 1, zone, 0.9, "clip.mp4", 0.5, "", [], config) is None
    # 3rd consecutive violating frame emits
    event_id = safety_rules.evaluate(person, 1, zone, 0.9, "clip.mp4", 0.6, "", [], config)
    assert event_id == 1


def test_cooldown_prevents_duplicate_events(tmp_path):
    db = tmp_path / "events.db"
    safety_rules = SafetyRules(db, consecutive_frames=1, cooldown_seconds=10.0)
    zone = {"id": "red_1", "level": "red", "restricted": True}
    config = {"priority_by_level": {"red": "high"}}
    person = (900, 100, 1000, 400)

    assert safety_rules.evaluate(person, 7, zone, 0.9, "clip.mp4", 1.0, "", [], config) == 1
    assert safety_rules.evaluate(person, 7, zone, 0.9, "clip.mp4", 5.0, "", [], config) is None
    assert safety_rules.evaluate(person, 7, zone, 0.9, "clip.mp4", 11.5, "", [], config) == 2


def test_ppe_disabled_skips_no_helmet_but_keeps_zone_intrusion(tmp_path):
    db = tmp_path / "events.db"
    safety_rules = SafetyRules(db, consecutive_frames=1, cooldown_seconds=0)
    config = {"priority_by_level": {"orange": "medium", "red": "high"}}
    orange = {"id": "orange_1", "level": "orange", "required_ppe": ["helmet"]}
    red = {"id": "red_1", "level": "red", "required_ppe": ["helmet"], "restricted": True}

    assert (
        safety_rules.evaluate(
            (500, 100, 600, 400), 1, orange, 0.9, "clip.mp4", 1.0, "", [], config, ppe_enabled=False
        )
        is None
    )
    assert (
        safety_rules.evaluate(
            (900, 100, 1000, 400), 2, red, 0.9, "clip.mp4", 1.0, "", [], config, ppe_enabled=False
        )
        == 1
    )
