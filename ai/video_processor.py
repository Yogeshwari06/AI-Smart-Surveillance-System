import cv2
import os
from yolo_handler import load_yolo_model, detect_objects

def run_camera_detection(model_path=None):
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    video_path = os.path.join(root_dir, 'backend', 'videos', 'sample.mp4')
    model = load_yolo_model(model_path)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: Cannot open video file {video_path}")
        return

    while True:
        success, frame = cap.read()
        if not success:
            # Loop the video
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            success, frame = cap.read()
            if not success:
                break

    while True:
        success, frame = cap.read()
        if not success:
            break

        results = detect_objects(frame, model)
        annotated = frame.copy()

        for box in results[0].boxes:
            cls = int(box.cls[0])
            if cls != 0:  # Only persons
                continue
            x1, y1, x2, y2 = box.xyxy[0].astype(int)
            conf = float(box.conf[0])
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                f'Person: {conf:.2f}',
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

        cv2.imshow('AI Smart Surveillance', annotated)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_camera_detection()
