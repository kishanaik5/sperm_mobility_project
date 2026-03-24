import cv2
import torch
from ultralytics import YOLO


class SpermDetector:
    """
    Wraps YOLOv8 for per-frame sperm detection.
    Resizes input to 416×416 for speed, then scales bboxes back to original dimensions.
    """

    def __init__(self, model_path: str):
        self.model = YOLO(model_path)
        
        # Best practice: use GPU if available, else fallback to CPU
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
            
        self.model.to(self.device)

    def detect(self, frame) -> list:
        """
        Args:
            frame: BGR numpy array (original resolution from cv2.VideoCapture)
        Returns:
            list of ([x, y, w, h], confidence, 'sperm') tuples — DeepSORT input format
        """
        h, w, _ = frame.shape
        frame_resized = cv2.resize(frame, (416, 416))

        with torch.no_grad():
            results = self.model(frame_resized, conf=0.25, imgsz=416)

        detections = []
        scale_x, scale_y = w / 416, h / 416

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])

                # Scale back to original frame dimensions
                x1, x2 = int(x1 * scale_x), int(x2 * scale_x)
                y1, y2 = int(y1 * scale_y), int(y2 * scale_y)

                # Clamp to frame boundaries
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if x2 <= x1 or y2 <= y1:
                    continue
                bw, bh = x2 - x1, y2 - y1
                if bw * bh < 50:   # skip tiny noise blobs
                    continue

                detections.append(([x1, y1, bw, bh], conf, 'sperm'))

        return detections
