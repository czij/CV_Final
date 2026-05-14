import numpy as np
import cv2
from utils import rotate_image, smooth
from overlay import overlay_image


class HatTryOn:
    def __init__(self, path):
        self.img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        self.prev_cx = None
        self.prev_cy = None
        self.prev_angle = None
        self.prev_width = None
        self.prev_height = None
        self._rotated_cache = None
        self._cache_angle = None

    def apply(self, frame, landmarks, scale=3.0, y_offset=0):
        h, w, _ = frame.shape

        left_eye = landmarks.landmark[33]
        right_eye = landmarks.landmark[263]
        forehead = landmarks.landmark[10]

        x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
        x2, y2 = int(right_eye.x * w), int(right_eye.y * h)
        fx, fy = int(forehead.x * w), int(forehead.y * h)

        cx = (x1 + x2) // 2

        dist = int(np.hypot(x2 - x1, y2 - y1))
        raw_width = dist * scale
        raw_height = raw_width * self.img.shape[0] / self.img.shape[1] * 1.2

        hat_width = int(smooth(self.prev_width, raw_width))
        hat_height = int(smooth(self.prev_height, raw_height))

        self.prev_width = float(hat_width)
        self.prev_height = float(hat_height)

        cy = int(fy - hat_height * 0.75 + y_offset)

        angle = -np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(angle) > 45:
            return frame

        cx = int(smooth(self.prev_cx, cx))
        cy = int(smooth(self.prev_cy, cy))
        angle = smooth(self.prev_angle, angle)

        self.prev_cx, self.prev_cy, self.prev_angle = cx, cy, angle

        if self._cache_angle is None or abs(angle - self._cache_angle) > 0.5:
            self._rotated_cache = rotate_image(self.img, angle, method='nearest')
            self._cache_angle = angle
        rotated = self._rotated_cache

        x = int(cx - hat_width / 2)
        y = int(cy)

        if 0 <= x and 0 <= y and x + hat_width < w and y + hat_height < h:
            return overlay_image(frame, rotated, x, y, hat_width, hat_height)

        return frame