import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from .db import init_db
from .detector import VisionDetector
from .rules import SafetyRules
from .zones import find_zone, load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MecaIntelligence safety monitoring")
    parser.add_argument("--source", required=True, help="Video file or webcam index")
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--ppe-model")
    parser.add_argument("--config", default="config/zones.yaml")
    parser.add_argument("--db", default="events.db")
    parser.add_argument("--output", default="outputs/annotated.mp4")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--debounce", type=int, default=30)
    parser.add_argument("--cooldown", type=float, default=30.0)
    return parser


def source_name(source: str) -> str:
    return "webcam" if source.isdigit() else Path(source).name


def run(args: argparse.Namespace) -> int:
    source_path = args.source
    source = int(source_path) if source_path.isdigit() else source_path
    if not isinstance(source, int) and not Path(source).exists():
        raise FileNotFoundError(f"Source does not exist: {source}")

    init_db(args.db)
    config = load_config(args.config)
    person_detector = VisionDetector(args.model, args.confidence, classes=[0])
    ppe_model_path = args.ppe_model or config.get("ppe_model", {}).get("weights")
    ppe_detector = (
        VisionDetector(ppe_model_path, args.confidence) if ppe_model_path else None
    )
    rules = SafetyRules(args.db, args.debounce, args.cooldown)

    if isinstance(source, int):
        capture = cv2.VideoCapture(source)
    else:
        capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ValueError(f"Could not open source: {source_path}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / args.stride,
        (width, height),
    )

    frame_number = 0
    event_count = 0
    started = time.time()
    try:
        for frame_number, result in enumerate(person_detector.track(source, stride=args.stride)):
            frame = result.plot()
            video_time_s = frame_number * args.stride / fps
            helmet_boxes = []

            if ppe_detector:
                ppe_result = ppe_detector.model.predict(
                    result.orig_img,
                    conf=args.confidence,
                    imgsz=640,
                    verbose=False,
                )[0]
                helmet_classes = set(config["ppe_model"].get("helmet_classes", ["helmet"]))
                no_helmet_classes = set(config["ppe_model"].get("no_helmet_classes", []))
                for box in ppe_result.boxes:
                    class_name = ppe_result.names[int(box.cls.item())]
                    if class_name in helmet_classes:
                        helmet_boxes.append(tuple(float(v) for v in box.xyxy[0].tolist()))
                    if class_name in no_helmet_classes:
                        pass

            if result.boxes is not None:
                for box in result.boxes:
                    person_box = tuple(float(v) for v in box.xyxy[0].tolist())
                    track_ids = getattr(box, "id", None)
                    track_id = int(track_ids.item()) if track_ids is not None else -1
                    confidence = float(box.conf.item())
                    foot_point = (
                        (person_box[0] + person_box[2]) / 2,
                        person_box[3],
                    )
                    zone = find_zone(foot_point, config)
                    if zone is None:
                        continue

                    cv2.polylines(
                        frame,
                        [__import__("numpy").array(zone["polygon"], dtype="int32")],
                        True,
                        (0, 165, 255),
                        2,
                    )
                    snapshot_path = ""
                    event_id = rules.evaluate(
                        person_box=person_box,
                        track_id=track_id,
                        zone=zone,
                        confidence=confidence,
                        source=source_name(source_path),
                        video_time_s=video_time_s,
                        image_path=snapshot_path,
                        helmet_boxes=helmet_boxes,
                        config=config,
                    )
                    if event_id is not None:
                        snapshot = Path("snapshots") / f"event_{event_id}.jpg"
                        snapshot.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(snapshot), frame)
                        from .db import list_events, init_db
                        import sqlite3
                        with sqlite3.connect(args.db) as connection:
                            connection.execute(
                                "UPDATE events SET image_path = ? WHERE id = ?",
                                (str(snapshot), event_id),
                            )
                        event_count += 1

            writer.write(frame)
    finally:
        capture.release()
        writer.release()

    elapsed = time.time() - started
    print(
        f"Processed source in {elapsed:.1f}s; "
        f"created {event_count} events; annotated video: {output}"
    )
    return 0


def main() -> None:
    raise SystemExit(run(build_parser().parse_args()))


if __name__ == "__main__":
    main()
