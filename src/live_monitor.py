"""Thread-safe real-time vision worker for the MecaIntelligence Streamlit dashboard."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .db import init_db
from .detector import VisionDetector
from .pipeline import ZONE_COLORS_BGR, resolve_video_fps, source_name
from .rules import SafetyRules
from .zones import find_zone, load_config, scale_config


@dataclass
class MonitorConfig:
    source: str
    model_path: str = "yolo26n.pt"
    ppe_model_path: str | None = None
    disable_ppe: bool = False
    zones_config_path: str = "config/zones.yaml"
    db_path: str = "events.db"
    snapshots_dir: str = "snapshots"
    confidence: float = 0.25
    stride: int = 2
    debounce: int = 15
    cooldown: float = 30.0
    loop_video: bool = True
    show_zone_fill: bool = True
    max_display_width: int = 960


@dataclass
class LiveSnapshot:
    running: bool
    status: str
    error: str | None
    frame_jpeg: bytes | None
    stats: dict[str, Any]
    active_rules: list[dict[str, Any]]
    logs: list[dict[str, str]]
    zone_occupancy: dict[str, int]
    session_events: list[dict[str, Any]]


def _local_clock() -> str:
    return datetime.now().strftime("%H:%M:%S.%f")[:-3]


def render_zone_map(config: dict, width: int = 640, height: int = 360) -> np.ndarray:
    """Render a clean schematic preview of configured zones for the dashboard."""
    scaled = scale_config(config, width, height)
    canvas = np.full((height, width, 3), (18, 24, 34), dtype=np.uint8)

    # Subtle grid
    for x in range(0, width, 64):
        cv2.line(canvas, (x, 0), (x, height), (30, 41, 59), 1)
    for y in range(0, height, 60):
        cv2.line(canvas, (0, y), (width, y), (30, 41, 59), 1)

    overlay = canvas.copy()
    for zone in scaled.get("zones", []):
        color = ZONE_COLORS_BGR.get(zone.get("level", ""), (0, 165, 255))
        poly = np.array(zone["polygon"], dtype=np.int32)
        cv2.fillPoly(overlay, [poly], color)
    cv2.addWeighted(overlay, 0.22, canvas, 0.78, 0, canvas)

    for zone in scaled.get("zones", []):
        color = ZONE_COLORS_BGR.get(zone.get("level", ""), (0, 165, 255))
        poly = np.array(zone["polygon"], dtype=np.int32)
        cv2.polylines(canvas, [poly], True, color, 2)
        cx = int(np.mean(poly[:, 0]))
        cy = int(np.mean(poly[:, 1]))
        title = zone["id"]
        sub = "RESTRICTED" if zone.get("restricted") else (
            f"PPE: {','.join(zone.get('required_ppe', []))}" if zone.get("required_ppe") else "Open zone"
        )
        cv2.putText(canvas, title, (max(8, cx - 48), max(24, cy - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, sub, (max(8, cx - 54), min(height - 10, cy + 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


class LiveMonitorEngine:
    """Background vision engine streaming annotated frames and live logging telemetry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._model_cache: dict[str, VisionDetector] = {}

        self._running = False
        self._status = "Standby"
        self._error: str | None = None
        self._frame_jpeg: bytes | None = None
        self._logs: deque[dict[str, str]] = deque(maxlen=250)
        self._session_events: deque[dict[str, Any]] = deque(maxlen=50)
        self._active_rules: list[dict[str, Any]] = []
        self._zone_occupancy: dict[str, int] = {}
        self._stats: dict[str, Any] = {
            "fps": 0.0,
            "frames_processed": 0,
            "people_count": 0,
            "session_events": 0,
            "video_time_s": 0.0,
            "model": "yolo26n.pt",
            "ppe_active": False,
            "source_label": "—",
            "resolution": "—",
        }

    def _log(self, stage: str, message: str, detail: str = "") -> None:
        entry = {
            "time": _local_clock(),
            "stage": stage,
            "message": message,
            "detail": detail,
        }
        with self._lock:
            self._logs.appendleft(entry)

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()

    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def get_snapshot(self) -> LiveSnapshot:
        with self._lock:
            return LiveSnapshot(
                running=self._running,
                status=self._status,
                error=self._error,
                frame_jpeg=self._frame_jpeg,
                stats=dict(self._stats),
                active_rules=list(self._active_rules),
                logs=list(self._logs),
                zone_occupancy=dict(self._zone_occupancy),
                session_events=list(self._session_events),
            )

    def _get_detector(self, model_path: str, confidence: float, classes: list[int] | None = None) -> VisionDetector:
        cache_key = f"{model_path}|{classes}"
        detector = self._model_cache.get(cache_key)
        if detector is None:
            detector = VisionDetector(model_path, confidence=confidence, classes=classes)
            self._model_cache[cache_key] = detector
        else:
            detector.confidence = confidence
            # Reset ByteTrack internal predictor state between sessions
            detector.model.predictor = None
        return detector

    def start(self, cfg: MonitorConfig) -> None:
        self.stop()
        self._stop_event.clear()
        with self._lock:
            self._running = True
            self._status = "Starting…"
            self._error = None
            self._frame_jpeg = None
            self._active_rules = []
            self._zone_occupancy = {}
            self._session_events.clear()
            self._stats.update(
                {
                    "fps": 0.0,
                    "frames_processed": 0,
                    "people_count": 0,
                    "session_events": 0,
                    "video_time_s": 0.0,
                    "model": Path(cfg.model_path).name,
                    "ppe_active": False,
                    "source_label": source_name(cfg.source),
                    "resolution": "—",
                }
            )
        self._thread = threading.Thread(
            target=self._run_loop,
            args=(cfg,),
            name="MecaIntelligenceLiveMonitor",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=4.0)
        with self._lock:
            self._running = False
            if self._status not in {"Error"}:
                self._status = "Stopped"

    def _draw_annotated_frame(
        self,
        frame: np.ndarray,
        config: dict,
        cfg: MonitorConfig,
        ppe_enabled: bool,
        person_entries: list[dict[str, Any]],
        helmet_boxes: list[tuple[float, float, float, float]],
        no_helmet_boxes: list[tuple[float, float, float, float]],
        video_time_s: float,
        fps: float,
        session_events: int,
        is_webcam: bool,
    ) -> np.ndarray:
        canvas = frame.copy()

        # 1. Semi-transparent zone fill + crisp borders + pill labels
        if cfg.show_zone_fill:
            overlay = canvas.copy()
            for zone in config.get("zones", []):
                color = ZONE_COLORS_BGR.get(zone.get("level", ""), (0, 165, 255))
                poly = np.array(zone["polygon"], dtype=np.int32)
                cv2.fillPoly(overlay, [poly], color)
            cv2.addWeighted(overlay, 0.12, canvas, 0.88, 0, canvas)

        for zone in config.get("zones", []):
            color = ZONE_COLORS_BGR.get(zone.get("level", ""), (0, 165, 255))
            poly = np.array(zone["polygon"], dtype=np.int32)
            cv2.polylines(canvas, [poly], True, color, 2, cv2.LINE_AA)
            ox = int(poly[0][0]) + 8
            oy = max(26, int(poly[0][1]) + 26)
            tag = f"{zone['id']} ({zone.get('level', '').upper()})"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(canvas, (ox - 4, oy - th - 6), (ox + tw + 6, oy + 4), (15, 23, 42), -1)
            cv2.putText(canvas, tag, (ox, oy - 1), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        # 2. Helmet / No-Helmet PPE boxes
        for hx1, hy1, hx2, hy2 in helmet_boxes:
            cv2.rectangle(canvas, (int(hx1), int(hy1)), (int(hx2), int(hy2)), (46, 204, 113), 2)
            cv2.putText(canvas, "Helmet", (int(hx1), max(16, int(hy1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (46, 204, 113), 2, cv2.LINE_AA)
        for nx1, ny1, nx2, ny2 in no_helmet_boxes:
            cv2.rectangle(canvas, (int(nx1), int(ny1)), (int(nx2), int(ny2)), (0, 0, 255), 2)
            cv2.putText(canvas, "No Helmet", (int(nx1), max(16, int(ny1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 2, cv2.LINE_AA)

        # 3. Person boxes with live compliance colors, foot dot, and debounce progress bar
        for p in person_entries:
            x1, y1, x2, y2 = (int(v) for v in p["box"])
            tid = p["track_id"]
            conf = p["confidence"]
            zone_id = p["zone_id"] or "outside"
            progress = p["debounce_frames"]
            threshold = p["debounce_threshold"]
            triggered = p["triggered"]

            if triggered:
                box_color = (0, 0, 255)
            elif progress > 0:
                box_color = (0, 165, 255)
            else:
                box_color = (235, 165, 45)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)
            # Foot point marker
            fx, fy = int(p["foot_point"][0]), int(p["foot_point"][1])
            cv2.circle(canvas, (fx, fy), 5, box_color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (fx, fy), 7, (255, 255, 255), 1, cv2.LINE_AA)

            label = f"ID:{tid} {conf:.2f} [{zone_id}]"
            if progress > 0:
                label += f" {progress}/{threshold}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            top = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, top - th - 8), (x1 + tw + 10, top), box_color, -1)
            cv2.putText(canvas, label, (x1 + 5, top - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # Inline debounce progress bar
            if progress > 0 and threshold > 0:
                bar_w = max(40, x2 - x1)
                fill_w = int(bar_w * min(1.0, progress / threshold))
                bar_y = min(canvas.shape[0] - 8, y2 + 6)
                cv2.rectangle(canvas, (x1, bar_y), (x1 + bar_w, bar_y + 6), (30, 41, 59), -1)
                cv2.rectangle(canvas, (x1, bar_y), (x1 + fill_w, bar_y + 6), (0, 165, 255) if not triggered else (0, 0, 255), -1)

        # 4. Bottom telemetry bar
        h, w = canvas.shape[:2]
        mode_tag = "LIVE CAM" if is_webcam else "VIDEO STREAM"
        ppe_tag = "PPE: ON" if ppe_enabled else "PPE: OFF"
        hud = f"{mode_tag} | {Path(cfg.model_path).name} | {ppe_tag} | {fps:.1f} FPS | People: {len(person_entries)} | t={video_time_s:.1f}s | Logged: {session_events}"
        cv2.rectangle(canvas, (0, h - 34), (w, h), (15, 23, 42), -1)
        dot_color = (0, 0, 255) if is_webcam else (46, 204, 113)
        cv2.circle(canvas, (16, h - 17), 5, dot_color, -1, cv2.LINE_AA)
        cv2.putText(canvas, hud, (28, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (241, 245, 249), 1, cv2.LINE_AA)
        return canvas

    def _run_loop(self, cfg: MonitorConfig) -> None:
        capture: cv2.VideoCapture | None = None
        try:
            init_db(cfg.db_path)
            raw_config = load_config(cfg.zones_config_path)
            is_webcam = cfg.source.isdigit()
            source_obj: int | str = int(cfg.source) if is_webcam else cfg.source

            if not is_webcam and not Path(cfg.source).exists():
                raise FileNotFoundError(f"Video source not found: {cfg.source}")

            self._log("SYSTEM", f"Loading person detector {cfg.model_path}…")
            t_load = time.perf_counter()
            person_detector = self._get_detector(cfg.model_path, cfg.confidence, classes=[0])
            load_ms = (time.perf_counter() - t_load) * 1000
            self._log("SYSTEM", f"Loaded {Path(cfg.model_path).name} with ByteTrack", f"{load_ms:.0f} ms")

            ppe_detector = None
            if not cfg.disable_ppe:
                configured_ppe = raw_config.get("ppe_model", {}).get("weights")
                ppe_path = cfg.ppe_model_path or configured_ppe
                if ppe_path and Path(ppe_path).is_file():
                    ppe_detector = self._get_detector(ppe_path, cfg.confidence, classes=None)
                    self._log("SYSTEM", f"Loaded PPE detector {ppe_path}")
                elif cfg.ppe_model_path:
                    raise FileNotFoundError(f"PPE model not found: {cfg.ppe_model_path}")
                elif ppe_path:
                    self._log(
                        "WARN",
                        f"PPE weights missing at '{ppe_path}' — no_helmet checks disabled",
                        "Supply a licensed PPE .pt checkpoint to enable helmet detection",
                    )
            else:
                self._log("SYSTEM", "PPE detection disabled by operator")

            ppe_enabled = ppe_detector is not None
            capture = cv2.VideoCapture(source_obj)
            if not capture.isOpened():
                hint = (
                    "Check macOS System Settings → Privacy & Security → Camera for your terminal/IDE, or try another camera index."
                    if is_webcam
                    else f"Verify the file exists and is a readable video: {cfg.source}"
                )
                raise RuntimeError(f"Could not open source '{cfg.source}'. {hint}")

            fps = resolve_video_fps(capture, source_obj)
            if not is_webcam:
                # Re-open after FPS probe so we start cleanly from frame 0
                capture.release()
                capture = cv2.VideoCapture(source_obj)

            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
            scaled_config = scale_config(raw_config, width, height)

            self._log(
                "SYSTEM",
                f"Stream opened: {source_name(cfg.source)} ({width}x{height} @ {fps:.1f} fps)",
                f"stride={cfg.stride}, debounce={cfg.debounce} frames, cooldown={cfg.cooldown:.0f}s",
            )

            with self._lock:
                self._status = "Live"
                self._stats["ppe_active"] = ppe_enabled
                self._stats["resolution"] = f"{width}x{height}"

            rules = SafetyRules(cfg.db_path, cfg.debounce, cfg.cooldown)
            snapshots_dir = Path(cfg.snapshots_dir)
            snapshots_dir.mkdir(parents=True, exist_ok=True)

            raw_frame_idx = 0
            processed_count = 0
            session_events = 0
            last_track_zone: dict[int, str | None] = {}
            last_logged_milestone: dict[tuple[int, str, str], int] = {}
            cooldown_logged_until: dict[tuple[int, str, str], float] = {}
            stream_started = time.perf_counter()
            ema_fps = 0.0

            while not self._stop_event.is_set():
                ok, raw_frame = capture.read()
                if not ok:
                    if not is_webcam and cfg.loop_video:
                        self._log("SYSTEM", "End of video reached — looping stream from start")
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        raw_frame_idx = 0
                        person_detector.model.predictor = None
                        rules = SafetyRules(cfg.db_path, cfg.debounce, cfg.cooldown)
                        last_track_zone.clear()
                        last_logged_milestone.clear()
                        cooldown_logged_until.clear()
                        continue
                    self._log("SYSTEM", "Stream finished")
                    break

                raw_frame_idx += 1
                if cfg.stride > 1 and (raw_frame_idx - 1) % cfg.stride != 0:
                    continue

                t0 = time.perf_counter()
                video_time_s = (
                    (t0 - stream_started)
                    if is_webcam
                    else ((raw_frame_idx - 1) / fps)
                )

                track_results = person_detector.model.track(
                    raw_frame,
                    conf=cfg.confidence,
                    classes=[0],
                    imgsz=640,
                    persist=True,
                    tracker="bytetrack.yaml",
                    verbose=False,
                )
                result = track_results[0]

                helmet_boxes: list[tuple[float, float, float, float]] = []
                no_helmet_boxes: list[tuple[float, float, float, float]] = []
                if ppe_detector is not None:
                    ppe_result = ppe_detector.model.predict(
                        raw_frame,
                        conf=cfg.confidence,
                        imgsz=640,
                        verbose=False,
                    )[0]
                    helmet_classes = set(scaled_config.get("ppe_model", {}).get("helmet_classes", ["helmet"]))
                    no_helmet_classes = set(scaled_config.get("ppe_model", {}).get("no_helmet_classes", []))
                    if ppe_result.boxes is not None:
                        for box in ppe_result.boxes:
                            cls_name = ppe_result.names[int(box.cls.item())]
                            coords = tuple(float(v) for v in box.xyxy[0].tolist())
                            if cls_name in helmet_classes:
                                helmet_boxes.append(coords)
                            elif cls_name in no_helmet_classes:
                                no_helmet_boxes.append(coords)

                zone_occ: dict[str, int] = {z["id"]: 0 for z in scaled_config.get("zones", [])}
                person_entries: list[dict[str, Any]] = []
                newly_emitted: list[tuple[int, dict[str, Any]]] = []

                if result.boxes is not None:
                    for box in result.boxes:
                        person_box = tuple(float(v) for v in box.xyxy[0].tolist())
                        track_ids = getattr(box, "id", None)
                        track_id = int(track_ids.item()) if track_ids is not None else -1
                        confidence = float(box.conf.item())
                        foot_point = ((person_box[0] + person_box[2]) / 2.0, person_box[3])
                        zone = find_zone(foot_point, scaled_config)
                        zone_id = zone["id"] if zone else None
                        if zone_id:
                            zone_occ[zone_id] = zone_occ.get(zone_id, 0) + 1

                        prev_zone = last_track_zone.get(track_id)
                        if zone_id != prev_zone:
                            last_track_zone[track_id] = zone_id
                            if zone is not None:
                                flags = []
                                if zone.get("restricted"):
                                    flags.append("restricted")
                                if zone.get("required_ppe"):
                                    flags.append(f"PPE={','.join(zone['required_ppe'])}")
                                self._log(
                                    "ZONE",
                                    f"Track #{track_id} entered {zone_id} (level={zone.get('level')})",
                                    ", ".join(flags) if flags else "open zone",
                                )
                            elif prev_zone is not None:
                                self._log("ZONE", f"Track #{track_id} left {prev_zone}")

                        event_id = None
                        triggered = False
                        debounce_frames = 0

                        if zone is not None:
                            t_db = time.perf_counter()
                            event_id = rules.evaluate(
                                person_box=person_box,
                                track_id=track_id,
                                zone=zone,
                                confidence=confidence,
                                source=source_name(cfg.source),
                                video_time_s=video_time_s,
                                image_path="",
                                helmet_boxes=helmet_boxes,
                                config=scaled_config,
                                ppe_enabled=ppe_enabled,
                                no_helmet_boxes=no_helmet_boxes,
                            )
                            db_ms = (time.perf_counter() - t_db) * 1000

                            # Inspect current counter/cooldown for this track + zone
                            ev_type_guess = "zone_intrusion" if zone.get("restricted") else "no_helmet"
                            ckey = (track_id, ev_type_guess, zone_id)
                            debounce_frames = rules.counters.get(ckey, 0)

                            if event_id is not None:
                                triggered = True
                                session_events += 1
                                priority = scaled_config["priority_by_level"][zone["level"]]
                                ev_record = {
                                    "id": event_id,
                                    "event_type": ev_type_guess,
                                    "zone_id": zone_id,
                                    "priority": priority,
                                    "confidence": round(confidence, 3),
                                    "track_id": track_id,
                                    "video_time_s": round(video_time_s, 2),
                                    "status": "pending",
                                    "db_ms": round(db_ms, 2),
                                }
                                newly_emitted.append((event_id, ev_record))
                                last_logged_milestone[ckey] = 0
                                self._log(
                                    "DEBOUNCE",
                                    f"Track #{track_id} in {zone_id}: {cfg.debounce}/{cfg.debounce} frames -> TRIGGERED {ev_type_guess}",
                                    f"conf={confidence:.2f}, t={video_time_s:.2f}s",
                                )
                                self._log(
                                    "DB",
                                    f"INSERT events id={event_id} ({ev_type_guess}, zone={zone_id}, priority={priority}, status=pending)",
                                    f"{db_ms:.1f} ms -> {cfg.db_path}",
                                )
                            elif debounce_frames > 0:
                                # Log milestones: frame 1, halfway, and cooldown suppression
                                half = max(2, cfg.debounce // 2)
                                prev_m = last_logged_milestone.get(ckey, 0)
                                if debounce_frames == 1 and prev_m != 1:
                                    last_logged_milestone[ckey] = 1
                                    self._log(
                                        "DEBOUNCE",
                                        f"Track #{track_id} in {zone_id}: accumulating {ev_type_guess} (1/{cfg.debounce})",
                                    )
                                elif debounce_frames == half and prev_m < half:
                                    last_logged_milestone[ckey] = half
                                    self._log(
                                        "DEBOUNCE",
                                        f"Track #{track_id} in {zone_id}: accumulating {ev_type_guess} ({half}/{cfg.debounce})",
                                    )
                                elif debounce_frames >= cfg.debounce:
                                    last_t = rules.last_emitted.get(ckey, -float("inf"))
                                    rem = max(0.0, cfg.cooldown - (video_time_s - last_t))
                                    if rem > 0 and video_time_s >= cooldown_logged_until.get(ckey, -1.0):
                                        cooldown_logged_until[ckey] = video_time_s + 5.0
                                        self._log(
                                            "COOLDOWN",
                                            f"Suppressed duplicate {ev_type_guess} for Track #{track_id} in {zone_id}",
                                            f"{rem:.1f}s remaining",
                                        )

                        person_entries.append(
                            {
                                "box": person_box,
                                "track_id": track_id,
                                "confidence": confidence,
                                "foot_point": foot_point,
                                "zone_id": zone_id,
                                "debounce_frames": debounce_frames,
                                "debounce_threshold": cfg.debounce,
                                "triggered": triggered,
                            }
                        )

                processed_count += 1
                iter_dt = max(1e-4, time.perf_counter() - t0)
                inst_fps = 1.0 / iter_dt
                ema_fps = inst_fps if ema_fps == 0.0 else (0.75 * ema_fps + 0.25 * inst_fps)

                annotated = self._draw_annotated_frame(
                    frame=raw_frame,
                    config=scaled_config,
                    cfg=cfg,
                    ppe_enabled=ppe_enabled,
                    person_entries=person_entries,
                    helmet_boxes=helmet_boxes,
                    no_helmet_boxes=no_helmet_boxes,
                    video_time_s=video_time_s,
                    fps=ema_fps,
                    session_events=session_events,
                    is_webcam=is_webcam,
                )

                # Save evidence snapshots for any newly emitted events and update DB path
                for ev_id, ev_record in newly_emitted:
                    snap_path = snapshots_dir / f"event_{ev_id}.jpg"
                    cv2.imwrite(str(snap_path), annotated)
                    with sqlite3.connect(cfg.db_path) as conn:
                        conn.execute(
                            "UPDATE events SET image_path = ? WHERE id = ?",
                            (str(snap_path), ev_id),
                        )
                    size_kb = snap_path.stat().st_size / 1024.0 if snap_path.exists() else 0.0
                    ev_record["image_path"] = str(snap_path)
                    self._log("SNAPSHOT", f"Saved evidence -> {snap_path}", f"{size_kb:.1f} KB")
                    with self._lock:
                        self._session_events.appendleft(ev_record)

                # Resize for snappy browser streaming
                disp = annotated
                if cfg.max_display_width and disp.shape[1] > cfg.max_display_width:
                    scale = cfg.max_display_width / disp.shape[1]
                    disp = cv2.resize(
                        disp,
                        (cfg.max_display_width, int(disp.shape[0] * scale)),
                        interpolation=cv2.INTER_AREA,
                    )

                ok_enc, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                jpeg_bytes = buf.tobytes() if ok_enc else None
                active_states = rules.get_active_states(video_time_s)

                with self._lock:
                    if jpeg_bytes is not None:
                        self._frame_jpeg = jpeg_bytes
                    self._active_rules = active_states
                    self._zone_occupancy = zone_occ
                    self._stats.update(
                        {
                            "fps": round(ema_fps, 1),
                            "frames_processed": processed_count,
                            "people_count": len(person_entries),
                            "session_events": session_events,
                            "video_time_s": round(video_time_s, 1),
                        }
                    )

                # Gentle pacing for video files so users can watch real-time detection comfortably
                if not is_webcam:
                    target_dt = cfg.stride / max(1.0, fps)
                    sleep_s = target_dt - (time.perf_counter() - t0)
                    if sleep_s > 0.005:
                        self._stop_event.wait(min(sleep_s, 0.2))

        except Exception as exc:
            self._log("ERROR", str(exc))
            with self._lock:
                self._error = str(exc)
                self._status = "Error"
        finally:
            if capture is not None:
                capture.release()
            with self._lock:
                self._running = False
                if self._status == "Live" or self._status == "Starting…":
                    self._status = "Stopped"
