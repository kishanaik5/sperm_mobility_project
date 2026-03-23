from ultralytics import YOLO
import cv2
import torch

class SpermDetector:
    def __init__(self, model_path):
        self.model = YOLO(model_path)
        self.device = "cpu"
        self.model.to(self.device)

    def detect(self, frame):
        h, w, _ = frame.shape

        # Resize for speed
        frame_resized = cv2.resize(frame, (416, 416))

        with torch.no_grad():
            results = self.model(frame_resized, conf=0.25, imgsz=416)

        detections = []

        scale_x = w / 416
        scale_y = h / 416

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                # Scale back to original frame
                x1 = int(x1 * scale_x)
                y1 = int(y1 * scale_y)
                x2 = int(x2 * scale_x)
                y2 = int(y2 * scale_y)

                # Clamp
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                # Validate
                if x2 <= x1 or y2 <= y1:
                    continue

                bw = x2 - x1
                bh = y2 - y1

                # Remove noise
                if bw * bh < 50:
                    continue

                detections.append(([x1, y1, bw, bh], conf, 'sperm'))

        return detections