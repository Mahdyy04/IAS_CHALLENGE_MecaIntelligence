from argparse import Namespace

from src import pipeline


def test_pipeline_initializes_database_before_loading_models(tmp_path, monkeypatch):
    source = tmp_path / "clip.mp4"
    source.touch()
    initialized_databases = []

    class Capture:
        def isOpened(self):
            return True

        def get(self, property_id):
            return {
                pipeline.cv2.CAP_PROP_FPS: 24,
                pipeline.cv2.CAP_PROP_FRAME_WIDTH: 1280,
                pipeline.cv2.CAP_PROP_FRAME_HEIGHT: 720,
            }[property_id]

        def release(self):
            pass

    class Writer:
        def write(self, frame):
            pass

        def release(self):
            pass

    class Detector:
        def __init__(self, *args, **kwargs):
            pass

        def track(self, source, stride):
            return iter(())

    monkeypatch.setattr(pipeline, "init_db", initialized_databases.append)
    monkeypatch.setattr(
        pipeline,
        "load_config",
        lambda path: {"zones": [], "ppe_model": {"weights": None}},
    )
    monkeypatch.setattr(pipeline, "VisionDetector", Detector)
    monkeypatch.setattr(pipeline.cv2, "VideoCapture", lambda source: Capture())
    monkeypatch.setattr(
        pipeline.cv2,
        "VideoWriter",
        lambda *args: Writer(),
    )
    monkeypatch.setattr(pipeline.cv2, "VideoWriter_fourcc", lambda *args: 0)

    args = Namespace(
        source=str(source),
        model="person.pt",
        ppe_model=None,
        config="config/zones.yaml",
        db=str(tmp_path / "events.db"),
        output=str(tmp_path / "annotated.mp4"),
        confidence=0.25,
        stride=2,
        debounce=30,
        cooldown=30.0,
    )

    assert pipeline.run(args) == 0
    assert initialized_databases == [args.db]


def test_default_model_is_yolo26():
    args = pipeline.build_parser().parse_args(["--source", "0"])
    assert args.model == "yolo26n.pt"


def test_resolve_video_fps_clamps_bogus_metadata():
    class BogusCapture:
        def get(self, property_id):
            return 1000.0

    assert pipeline.resolve_video_fps(BogusCapture(), 0) == 30.0


def test_explicit_missing_ppe_model_raises(tmp_path, monkeypatch):
    source = tmp_path / "clip.mp4"
    source.touch()

    class DummyDetector:
        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(pipeline, "init_db", lambda path: None)
    monkeypatch.setattr(
        pipeline,
        "load_config",
        lambda path: {"zones": [], "ppe_model": {"weights": None}},
    )
    monkeypatch.setattr(pipeline, "VisionDetector", DummyDetector)

    args = Namespace(
        source=str(source),
        model="yolo26n.pt",
        ppe_model=str(tmp_path / "missing_ppe.pt"),
        config="config/zones.yaml",
        db=str(tmp_path / "events.db"),
        output=str(tmp_path / "annotated.mp4"),
        confidence=0.25,
        stride=2,
        debounce=15,
        cooldown=30.0,
    )

    try:
        pipeline.run(args)
        assert False, "Expected FileNotFoundError for missing explicit --ppe-model"
    except FileNotFoundError:
        pass
