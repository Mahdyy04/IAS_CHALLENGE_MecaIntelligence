import time

from src.live_monitor import LiveMonitorEngine, MonitorConfig, render_zone_map
from src.rules import SafetyRules
from src.zones import scale_config


def test_scale_config_scales_polygons_to_frame_dimensions():
    config = {
        "camera_resolution": [1280, 720],
        "zones": [
            {"id": "z1", "level": "red", "polygon": [[0, 0], [640, 0], [640, 720], [0, 720]]}
        ],
    }
    scaled = scale_config(config, 640, 360)
    assert scaled["camera_resolution"] == [640, 360]
    assert scaled["zones"][0]["polygon"] == [[0, 0], [320, 0], [320, 360], [0, 360]]


def test_render_zone_map_returns_rgb_image():
    config = {
        "camera_resolution": [1280, 720],
        "zones": [
            {"id": "red_1", "level": "red", "polygon": [[850, 0], [1280, 0], [1280, 720], [850, 720]], "restricted": True}
        ],
    }
    img = render_zone_map(config, width=320, height=180)
    assert img.shape == (180, 320, 3)


def test_rules_get_active_states_reports_debounce_and_cooldown(tmp_path):
    rules = SafetyRules(tmp_path / "events.db", consecutive_frames=3, cooldown_seconds=10.0)
    zone = {"id": "red_1", "level": "red", "restricted": True}
    cfg = {"priority_by_level": {"red": "high"}}

    rules.evaluate((900, 100, 1000, 400), 4, zone, 0.9, "cam", 1.0, "", [], cfg)
    states = rules.get_active_states(1.0)
    assert len(states) == 1
    assert states[0]["track_id"] == 4
    assert states[0]["frames"] == 1
    assert states[0]["threshold"] == 3
    assert states[0]["cooldown_remaining_s"] == 0.0

    # Trigger on frame 3
    rules.evaluate((900, 100, 1000, 400), 4, zone, 0.9, "cam", 2.0, "", [], cfg)
    ev = rules.evaluate((900, 100, 1000, 400), 4, zone, 0.9, "cam", 3.0, "", [], cfg)
    assert ev == 1
    states_after = rules.get_active_states(5.0)
    assert states_after[0]["cooldown_remaining_s"] == 8.0


def test_live_monitor_reports_missing_source_cleanly(tmp_path):
    engine = LiveMonitorEngine()
    engine.start(
        MonitorConfig(
            source=str(tmp_path / "does_not_exist.mp4"),
            db_path=str(tmp_path / "events.db"),
        )
    )
    deadline = time.time() + 5.0
    while engine.is_running() and time.time() < deadline:
        time.sleep(0.05)
    snap = engine.get_snapshot()
    assert not snap.running
    assert snap.status == "Error"
    assert snap.error is not None
    assert any(entry["stage"] == "ERROR" for entry in snap.logs)
