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
