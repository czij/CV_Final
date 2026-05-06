import numpy as np
from utils import rotate_image, smooth
from overlay import overlay_image
import cv2

class GlassesTryOn:
    def __init__(self, path):
        self.img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        self.prev_cx = None
        self.prev_cy = None
        self.prev_angle = None

    def apply(self, frame, landmarks):
        h, w, _ = frame.shape

        left_eye = landmarks.landmark[33]
        right_eye = landmarks.landmark[263]

        x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
        x2, y2 = int(right_eye.x * w), int(right_eye.y * h)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        dist = int(np.hypot(x2 - x1, y2 - y1))
        raw_width = dist * 2.0
        raw_height = raw_width * self.img.shape[0] / self.img.shape[1]

        # smooth sizes
        width = int(smooth(self.prev_width if hasattr(self, 'prev_width') else None, raw_width))
        height = int(smooth(self.prev_height if hasattr(self, 'prev_height') else None, raw_height))
        self.prev_width = float(width)
        self.prev_height = float(height)

        angle = -np.degrees(np.arctan2(y2 - y1, x2 - x1))

        if abs(angle) > 40:
            return frame

        # 平滑
        cx = int(smooth(self.prev_cx, cx))
        cy = int(smooth(self.prev_cy, cy))
        angle = smooth(self.prev_angle, angle)

        self.prev_cx, self.prev_cy, self.prev_angle = cx, cy, angle

        rotated = rotate_image(self.img, angle)

        x = int(cx - width / 2)
        y = int(cy - height / 2)

        if 0 <= x < w and 0 <= y < h and x + width < w and y + height < h:
            return overlay_image(frame, rotated, x, y, width, height)

        return frame