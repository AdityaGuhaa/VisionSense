import torch
from ultralytics import YOLO
from config import YOLO_MODEL, YOLO_DEVICE


def pick_device():
    """GPU first (NVIDIA CUDA, then Apple's GPU via MPS); CPU only when no GPU is available."""
    if YOLO_DEVICE:
        return YOLO_DEVICE
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    print("WARNING: no GPU available for YOLO, falling back to CPU")
    return "cpu"


class ObjectDetector:

    def __init__(self):
        self.model = YOLO(YOLO_MODEL)
        self.device = pick_device()
        print(f"YOLO model: {YOLO_MODEL} on {self.device}")

    def detect(self, frame):

        results = self.model(frame, device=self.device, verbose=False)

        detections = []

        for box in results[0].boxes:
            cls_id = int(box.cls)
            label = self.model.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detections.append({
                "label": label,
                "bbox": (x1, y1, x2, y2)
            })

        return detections