import os
from ultralytics import YOLO

def load_yolo_model(model_path=None, conf=0.25, iou=0.45):
    if model_path is None:
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
        model_path = os.path.join(root, 'models', 'yolov8n.pt')

    return YOLO(model_path)

def detect_objects(image, model, conf=0.25):
    return model(image, imgsz=640, conf=conf)
