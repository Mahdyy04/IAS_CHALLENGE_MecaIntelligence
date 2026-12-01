import argparse
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np

from .db import init_db
from .detector import VisionDetector
from .rules import SafetyRules
from .zones import find_zone, load_config


ZONE_COLORS_BGR = {
    "green": (46, 204, 113),
    "orange": (0, 165, 255),
    "red": (0, 0, 255),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run MecaIntelligence safety monitoring")
    parser.add_argument("--source", required=True, help="Video file or webcam index")
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--ppe-model")
    parser.add_argument(
        "--no-ppe",
        action="store_true",
        help="Disable PPE model inference (skip no_helmet checks)",
    )
    parser.add_argument("--config", default="config/zones.yaml")
    parser.add_argument("--db", default="events.db")
    parser.add_argument("--output", default="outputs/annotated.mp4")
    parser.add_argument("--snapshots-dir", default="snapshots")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--debounce", type=int, default=15)
    parser.add_argument("--cooldown", type=float, default=30.0)
    return parser


def source_name(source: str) -> str:
    return "webcam" if source.isdigit() else Path(source).name


def resolve_video_fps(capture: cv2.VideoCapture, source: str | int) -> float:
    """Return a sane FPS value even for VFR clips that report bogus metadata (e.g. 1000 fps)."""
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if 1.0 <= fps <= 120.0:
        return fps

    if not isinstance(source, int) and hasattr(capture, "read"):
        frame_count = 0
        last_pos_ms = 0.0
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            pos_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            if pos_ms > 0:
                last_pos_ms = pos_ms
            frame_count += 1
        if frame_count > 1 and last_pos_ms > 0:
            measured = frame_count / (last_pos_ms / 1000.0)
            if 1.0 <= measured <= 120.0:
                return measured

    return 30.0


def draw_zones(frame: np.ndarray, config: dict) -> None:
    for zone in config.get("zones", []):
        color = ZONE_COLORS_BGR.get(zone.get("level", ""), (0, 165, 255))
        polygon = np.array(zone["polygon"], dtype="int32")
        cv2.polylines(frame, [polygon], True, color, 2)
        origin_x, origin_y = int(polygon[0][0]) + 8, max(24, int(polygon[0][1]) + 24)
        label = f"{zone['id']} ({zone.get('level', '')})"
        cv2.putText(
            frame,
            label,
            (origin_x, origin_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )


def draw_hud(
    frame: np.ndarray,
    model_name: str,
    ppe_enabled: bool,
    video_time_s: float,
    event_count: int,
) -> None:
    ppe_text = "PPE: ON" if ppe_enabled else "PPE: OFF (no weights)"
    text = f"Model: {model_name} | {ppe_text} | t={video_time_s:.1f}s | Events: {event_count}"
    cv2.rectangle(frame, (8, frame.shape[0] - 34), (min(frame.shape[1] - 8, 760), frame.shape[0] - 6), (20, 20, 20), -1)
    cv2.putText(
        frame,
        text,
        (16, frame.shape[0] - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def run(args: argparse.Namespace) -> int:
    source_path = args.source
    source = int(source_path) if source_path.isdigit() else source_path
    if not isinstance(source, int) and not Path(source).exists():
        raise FileNotFoundError(f"Source does not exist: {source}")
    if args.stride < 1:
        raise ValueError("--stride must be >= 1")

    init_db(args.db)
    config = load_config(args.config)
    person_detector = VisionDetector(args.model, args.confidence, classes=[0])

    ppe_detector = None
    if not getattr(args, "no_ppe", False):
        explicit_ppe = args.ppe_model
        configured_ppe = config.get("ppe_model", {}).get("weights")
        ppe_model_path = explicit_ppe or configured_ppe
        if ppe_model_path:
            if Path(ppe_model_path).is_file():
                ppe_detector = VisionDetector(ppe_model_path, args.confidence)
            elif explicit_ppe:
                raise FileNotFoundError(f"PPE model does not exist: {explicit_ppe}")
            else:
                print(
                    f"[WARNING] Configured PPE model not found at '{ppe_model_path}'. "
                    "Running without PPE detection (no_helmet checks disabled)."
                )

    ppe_enabled = ppe_detector is not None
    rules = SafetyRules(args.db, args.debounce, args.cooldown)

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise ValueError(f"Could not open source: {source_path}")

    fps = resolve_video_fps(capture, source)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    snapshots_dir = Path(getattr(args, "snapshots_dir", "snapshots"))
    writer = cv2.VideoWriter(
        str(output),
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(1.0, fps / args.stride),
        (width, height),
    )

    event_count = 0
    started = time.time()
    try:
        for frame_number, result in enumerate(person_detector.track(source, stride=args.stride)):
            frame = result.plot()
            video_time_s = frame_number * args.stride / fps
            helmet_boxes: list[tuple] = []
            no_helmet_boxes: list[tuple] = []

            draw_zones(frame, config)

            if ppe_detector:
                ppe_result = ppe_detector.model.predict(
                    result.orig_img,
                    conf=args.confidence,
                    imgsz=640,
                    verbose=False,
                )[0]
                helmet_classes = set(config.get("ppe_model", {}).get("helmet_classes", ["helmet"]))
                no_helmet_classes = set(config.get("ppe_model", {}).get("no_helmet_classes", []))
                if ppe_result.boxes is not None:
                    for box in ppe_result.boxes:
                        class_name = ppe_result.names[int(box.cls.item())]
                        coords = tuple(float(v) for v in box.xyxy[0].tolist())
                        x1, y1, x2, y2 = (int(v) for v in coords)
                        if class_name in helmet_classes:
                            helmet_boxes.append(coords)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (46, 204, 113), 2)
                            cv2.putText(
                                frame,
                                class_name,
                                (x1, max(16, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (46, 204, 113),
                                2,
                                cv2.LINE_AA,
                            )
                        elif class_name in no_helmet_classes:
                            no_helmet_boxes.append(coords)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                            cv2.putText(
                                frame,
                                class_name,
                                (x1, max(16, y1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 0, 255),
                                2,
                                cv2.LINE_AA,
                            )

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
                        ppe_enabled=ppe_enabled,
                        no_helmet_boxes=no_helmet_boxes,
                    )
                    if event_id is not None:
                        snapshot = snapshots_dir / f"event_{event_id}.jpg"
                        snapshot.parent.mkdir(parents=True, exist_ok=True)
                        draw_hud(frame, Path(args.model).name, ppe_enabled, video_time_s, event_count + 1)
                        cv2.imwrite(str(snapshot), frame)
                        with sqlite3.connect(args.db) as connection:
                            connection.execute(
                                "UPDATE events SET image_path = ? WHERE id = ?",
                                (str(snapshot), event_id),
                            )
                        event_count += 1

            draw_hud(frame, Path(args.model).name, ppe_enabled, video_time_s, event_count)
            writer.write(frame)
    finally:
        writer.release()

    elapsed = time.time() - started
    print(
        f"Processed source ({fps:.2f} fps, stride={args.stride}) in {elapsed:.1f}s; "
        f"created {event_count} events; annotated video: {output}"
    )
    return 0


def main() -> None:
    raise SystemExit(run(build_parser().parse_args()))


if __name__ == "__main__":
    main()
