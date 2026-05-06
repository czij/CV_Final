import numpy as np
import cv2
from utils import smooth
from overlay import overlay_image

class EarringTryOn:
    def __init__(self, left_path, right_path):
        self.left_img = cv2.imread(left_path, cv2.IMREAD_UNCHANGED)
        self.right_img = cv2.imread(right_path, cv2.IMREAD_UNCHANGED)
        if self.left_img is None or self.right_img is None:
            raise ValueError("❌ Earring image not found. Check your file path!")

        self.prev_lx = None
        self.prev_ly = None
        self.prev_rx = None
        self.prev_ry = None

    def apply(self, frame, landmarks):
        h, w, _ = frame.shape

        # ===== landmarks =====
        left_ear = landmarks.landmark[234]
        right_ear = landmarks.landmark[454]

        left_eye = landmarks.landmark[33]
        right_eye = landmarks.landmark[263]

        # 原始耳朵位置
        lx = left_ear.x * w
        ly = left_ear.y * h
        rx = right_ear.x * w
        ry = right_ear.y * h

        x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
        x2, y2 = int(right_eye.x * w), int(right_eye.y * h)

        # ===== 尺寸（稍微小一点更像在后面）=====
        eye_dist = np.hypot(x2 - x1, y2 - y1)
        raw_size = eye_dist * 0.35

        size = int(smooth(self.prev_size if hasattr(self, 'prev_size') else None, raw_size))
        self.prev_size = float(size)

        lh, lw = self.left_img.shape[:2]
        rh, rw = self.right_img.shape[:2]

        left_h = int(size * lh / lw)
        right_h = int(size * rh / rw)

        # ===== ⭐ 往脸里面偏一点（关键，让它像在后面）=====
        lx = lx - size * 0.03
        rx = rx + size * 0.03

        # ===== 往上/下微调（你可以自己调）=====
        ly = ly + left_h * 0.2
        ry = ry + right_h * 0.2

        # ===== 平滑 =====
        lx = smooth(self.prev_lx, lx)
        ly = smooth(self.prev_ly, ly)
        rx = smooth(self.prev_rx, rx)
        ry = smooth(self.prev_ry, ry)

        self.prev_lx, self.prev_ly = float(lx), float(ly)
        self.prev_rx, self.prev_ry = float(rx), float(ry)

        # ===== 位置 =====
        x_left = int(lx - size / 2)
        y_left = int(ly)

        x_right = int(rx - size / 2)
        y_right = int(ry)

        # ===== overlay =====
        if 0 <= x_left and 0 <= y_left and x_left + size < w and y_left + left_h < h:
            frame = overlay_image(frame, self.left_img, x_left, y_left, size, left_h)

        if 0 <= x_right and 0 <= y_right and x_right + size < w and y_right + right_h < h:
            frame = overlay_image(frame, self.right_img, x_right, y_right, size, right_h)

        return frame