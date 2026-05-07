import os
import cv2
from ultralytics import YOLO

class YOLODetector:
    def __init__(self, model_path=None, conf=0.25, iou=0.45):
        root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        default_model = os.path.join(root_dir, 'ai', 'models', 'yolov8n.pt')
        self.model_path = model_path or default_model
        self.conf = conf
        self.iou = iou
        self.model = None

    def load(self):
        self.model = YOLO(self.model_path)
        return self.model

    def detect_frame(self, frame):
        if self.model is None:
            self.load()

        results = self.model(frame, imgsz=640, conf=self.conf, iou=self.iou)
        return results

    @staticmethod
    def annotate_frame(frame, results):
        annotated = frame.copy()
        if not results:
            return annotated

        boxes = results[0].boxes
        for box in boxes:
            cls = int(box.cls[0])
            if cls != 0:  # Only detect persons (class 0 in COCO)
                continue
            x1, y1, x2, y2 = box.xyxy[0].astype(int)
            conf = float(box.conf[0])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 180, 255), 2)
            cv2.putText(
                annotated,
                f'Person: {conf:.2f}',
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
        return annotated
