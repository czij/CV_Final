import numpy as np
import cv2
from utils import smooth
from overlay import overlay_image


class EarringTryOn:
    def __init__(self, left_path, right_path):
        self.left_img = cv2.imread(left_path, cv2.IMREAD_UNCHANGED)
        self.right_img = cv2.imread(right_path, cv2.IMREAD_UNCHANGED)

        self.prev_lx = None
        self.prev_ly = None
        self.prev_rx = None
        self.prev_ry = None
        self.prev_size = None

    def apply(self, frame, landmarks, scale=1.0, y_offset=0, x_offset=0):
        h, w, _ = frame.shape

        left_ear = landmarks.landmark[234]
        right_ear = landmarks.landmark[454]
        left_eye = landmarks.landmark[33]
        right_eye = landmarks.landmark[263]

        lx = left_ear.x * w
        ly = left_ear.y * h
        rx = right_ear.x * w
        ry = right_ear.y * h

        x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
        x2, y2 = int(right_eye.x * w), int(right_eye.y * h)

        eye_dist = np.hypot(x2 - x1, y2 - y1)
        raw_size = eye_dist * 0.35 * scale

        size = int(smooth(self.prev_size, raw_size))
        self.prev_size = float(size)

        lh, lw = self.left_img.shape[:2]
        rh, rw = self.right_img.shape[:2]

        left_h = int(size * lh / lw)
        right_h = int(size * rh / rw)

        lx = lx - size * 0.03 - x_offset
        rx = rx + size * 0.03 + x_offset

        ly = ly + left_h * 0.2 + y_offset
        ry = ry + right_h * 0.2 + y_offset

        lx = smooth(self.prev_lx, lx)
        ly = smooth(self.prev_ly, ly)
        rx = smooth(self.prev_rx, rx)
        ry = smooth(self.prev_ry, ry)

        self.prev_lx, self.prev_ly = float(lx), float(ly)
        self.prev_rx, self.prev_ry = float(rx), float(ry)

        x_left = int(lx - size / 2)
        y_left = int(ly)

        x_right = int(rx - size / 2)
        y_right = int(ry)

        if 0 <= x_left and 0 <= y_left and x_left + size < w and y_left + left_h < h:
            frame = overlay_image(frame, self.left_img, x_left, y_left, size, left_h)

        if 0 <= x_right and 0 <= y_right and x_right + size < w and y_right + right_h < h:
            frame = overlay_image(frame, self.right_img, x_right, y_right, size, right_h)

        return frame