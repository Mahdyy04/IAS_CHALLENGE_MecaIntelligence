from pathlib import Path

from ultralytics import YOLO


class VisionDetector:
    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.25,
        classes: list[int] | None = None,
    ) -> None:
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.classes = classes

    def track(self, source: str | Path, stream: bool = True, stride: int = 2):
        return self.model.track(
            source=str(source),
            conf=self.confidence,
            classes=self.classes,
            imgsz=640,
            stream=stream,
            persist=True,
            tracker="bytetrack.yaml",
            vid_stride=stride,
            verbose=False,
        )
