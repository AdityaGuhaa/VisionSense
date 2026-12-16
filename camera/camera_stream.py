import cv2
from config import CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT

class CameraStream:
    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {CAMERA_INDEX}. On macOS, allow camera access for your terminal "
                "in System Settings > Privacy & Security > Camera, or try VISIONSENSE_CAMERA=1."
            )
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    def read(self):
        ret, frame = self.cap.read()
        return ret, frame

    def release(self):
        self.cap.release()