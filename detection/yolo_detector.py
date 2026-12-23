import os
import cv2
from ultralytics import YOLO


class YOLOv8Detector:
    """YOLOv8 person detector (COCO class 0 = person) with bounding box extraction."""

    def __init__(self, model_path=None, conf=0.35, device=None):
        if model_path is None:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidates = [
                os.path.join(root, "weights", "best.pt"),
                os.path.join(root, "models", "yolo", "best.pt"),
                os.path.join(root, "yolov8n.pt"),
            ]
            model_path = next((p for p in candidates if os.path.exists(p)), "yolov8n.pt")

        self.model = YOLO(model_path)
        self.conf = conf
        self.device = device

    def detect(self, frame):
        """
        Run person detection on a BGR frame.
        Returns: (bboxes, person_count, annotated_frame)
            bboxes: list of (x1, y1, x2, y2) integer tuples
        """
        results = self.model(frame, classes=[0], conf=self.conf, verbose=False)
        bboxes = []
        annotated_frame = frame.copy()

        if results and len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                if cls_id == 0:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    bboxes.append((x1, y1, x2, y2))
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        return bboxes, len(bboxes), annotated_frame


class YOLODetector(YOLOv8Detector):
    """Backward-compatible wrapper returning (annotated_frame, person_count)."""

    def detect(self, frame):
        _, count, annotated_frame = super().detect(frame)
        return annotated_frame, count
