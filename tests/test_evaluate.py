from src.db import insert_event
from src.evaluate import evaluate


def test_evaluate_matches_within_interval_and_tolerance(tmp_path):
    gt = tmp_path / "ground_truth.csv"
    gt.write_text(
        "clip,start_s,end_s,event_type,zone_id\n"
        "clip.mp4,2.0,8.0,zone_intrusion,red_1\n"
        "clip.mp4,15.0,20.0,no_helmet,orange_1\n",
        encoding="utf-8",
    )
    db = tmp_path / "events.db"
    # Matches inside [2.0, 8.0] (would have failed old start_s +/- 2.0 check!)
    insert_event(
        {
            "event_type": "zone_intrusion",
            "timestamp": "2026-12-01T10:00:00+00:00",
            "video_time_s": 5.5,
            "source": "clip.mp4",
            "zone_id": "red_1",
            "priority": "high",
        },
        db,
    )
    # Extra false positive
    insert_event(
        {
            "event_type": "zone_intrusion",
            "timestamp": "2026-12-01T10:00:10+00:00",
            "video_time_s": 25.0,
            "source": "clip.mp4",
            "zone_id": "red_1",
            "priority": "high",
        },
        db,
    )

    result = evaluate(str(gt), str(db), tolerance=2.0)
    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["precision"] == 0.5
    assert result["recall"] == 0.5
    assert result["mean_detection_delay_s"] == 3.5
