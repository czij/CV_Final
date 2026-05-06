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

    def apply(self, frame, landmarks, scale=3.0):
        h, w, _ = frame.shape

        left_eye = landmarks.landmark[33]
        right_eye = landmarks.landmark[263]
        forehead = landmarks.landmark[10]

        x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
        x2, y2 = int(right_eye.x * w), int(right_eye.y * h)
        fx, fy = int(forehead.x * w), int(forehead.y * h)

        cx = (x1 + x2) // 2

        # ⭐ 用外部 scale 控制大小
        dist = int(np.hypot(x2 - x1, y2 - y1))
        raw_hat_width = dist * scale
        raw_hat_height = raw_hat_width * self.img.shape[0] / self.img.shape[1] * 1.2

        hat_width = int(smooth(self.prev_width if hasattr(self, 'prev_width') else None, raw_hat_width))
        hat_height = int(smooth(self.prev_height if hasattr(self, 'prev_height') else None, raw_hat_height))
        self.prev_width = float(hat_width)
        self.prev_height = float(hat_height)

        # ⭐ 位置（稍微高一点更自然）
        cy = int(fy - hat_height * 0.75)

        angle = -np.degrees(np.arctan2(y2 - y1, x2 - x1))

        if abs(angle) > 45:
            return frame

        # 平滑
        cx = int(smooth(self.prev_cx, cx))
        cy = int(smooth(self.prev_cy, cy))
        angle = smooth(self.prev_angle, angle)

        self.prev_cx, self.prev_cy, self.prev_angle = cx, cy, angle

        rotated = rotate_image(self.img, angle)

        x = int(cx - hat_width / 2)
        y = int(cy)

        if 0 <= x < w and 0 <= y < h and x + hat_width < w and y + hat_height < h:
            return overlay_image(frame, rotated, x, y, hat_width, hat_height)

        return frame