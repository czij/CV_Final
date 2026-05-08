import numpy as np
import cv2
from utils import smooth
from overlay import overlay_image


class NecklaceTryOn:
    def __init__(self, path):
        self.img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        self.prev_cx = None
        self.prev_cy = None
        self.prev_width = None
        self.prev_height = None

    def apply(self, frame, landmarks, scale=1.0, y_offset=0):
        h, w, _ = frame.shape

        left_shoulder = landmarks.landmark[11]
        right_shoulder = landmarks.landmark[12]

        x1, y1 = int(left_shoulder.x * w), int(left_shoulder.y * h)
        x2, y2 = int(right_shoulder.x * w), int(right_shoulder.y * h)

        cx = (x1 + x2) // 2
        cy = int((y1 + y2) / 2)

        dist = int(np.hypot(x2 - x1, y2 - y1))
        raw_width = dist * 0.6 * scale

        ih, iw = self.img.shape[:2]
        raw_height = raw_width * ih / iw

        width = int(smooth(self.prev_width, raw_width))
        height = int(smooth(self.prev_height, raw_height))

        self.prev_width = float(width)
        self.prev_height = float(height)

        cy = cy - int(height * 0.5) + int(y_offset)

        cx = smooth(self.prev_cx, cx)
        cy = smooth(self.prev_cy, cy)

        self.prev_cx, self.prev_cy = cx, cy

        x = int(cx - width / 2)
        y = int(cy)

        if 0 <= x and 0 <= y and x + width < w and y + height < h:
            frame = overlay_image(frame, self.img, x, y, width, height)

        return frame