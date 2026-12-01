from pathlib import Path

import cv2
import numpy as np
import yaml


def load_config(path: str | Path = "config/zones.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not config or "zones" not in config:
        raise ValueError(f"Invalid zone configuration: {path}")
    return config


def scale_config(config: dict, frame_width: int, frame_height: int) -> dict:
    """Scale configured polygons from camera_resolution to the actual frame size."""
    base_res = config.get("camera_resolution")
    if not base_res or len(base_res) != 2 or frame_width <= 0 or frame_height <= 0:
        return config
    base_w, base_h = float(base_res[0]), float(base_res[1])
    if base_w <= 0 or base_h <= 0 or (int(base_w) == frame_width and int(base_h) == frame_height):
        return config

    sx = frame_width / base_w
    sy = frame_height / base_h
    scaled_zones = []
    for zone in config["zones"]:
        scaled_zone = dict(zone)
        scaled_zone["polygon"] = [
            [int(round(x * sx)), int(round(y * sy))] for x, y in zone["polygon"]
        ]
        scaled_zones.append(scaled_zone)

    scaled = dict(config)
    scaled["camera_resolution"] = [frame_width, frame_height]
    scaled["zones"] = scaled_zones
    return scaled


def point_in_zone(point: tuple[float, float], polygon: list[list[int]]) -> bool:
    polygon_array = [ (float(x), float(y)) for x, y in polygon ]
    return cv2.pointPolygonTest(
        np.array(polygon_array, dtype="float32"),
        point,
        False,
    ) >= 0


def find_zone(point: tuple[float, float], config: dict) -> dict | None:
    for zone in config["zones"]:
        if point_in_zone(point, zone["polygon"]):
            return zone
    return None
