import numpy as np
import cv2
from utils import rotate_image, smooth
from overlay import overlay_image


class GlassesTryOn:
    def __init__(self, path):
        self.img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        self.prev_cx = None
        self.prev_cy = None
        self.prev_angle = None
        self.prev_width = None
        self.prev_height = None
        # responsiveness tuning
        self.angle_alpha = 0.45  # lower = more responsive rotation
        self.pos_alpha = 0.8     # position smoothing
        self.size_alpha = 0.7    # size smoothing

    def apply(self, frame, landmarks, scale=1.0, y_offset=0):
        h, w, _ = frame.shape

        left_eye = landmarks.landmark[33]
        right_eye = landmarks.landmark[263]

        x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
        x2, y2 = int(right_eye.x * w), int(right_eye.y * h)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2 + int(y_offset)

        dist = int(np.hypot(x2 - x1, y2 - y1))
        raw_width = dist * 2.0 * scale
        raw_height = raw_width * self.img.shape[0] / self.img.shape[1]

        width = int(smooth(self.prev_width, raw_width, alpha=self.size_alpha))
        height = int(smooth(self.prev_height, raw_height, alpha=self.size_alpha))

        self.prev_width = float(width)
        self.prev_height = float(height)

        angle = -np.degrees(np.arctan2(y2 - y1, x2 - x1))
        # clamp angle to reasonable range but allow rendering at larger rotations
        angle = max(min(angle, 80.0), -80.0)

        cx = int(smooth(self.prev_cx, cx, alpha=self.pos_alpha))
        cy = int(smooth(self.prev_cy, cy, alpha=self.pos_alpha))
        angle = smooth(self.prev_angle, angle, alpha=self.angle_alpha)

        self.prev_cx, self.prev_cy, self.prev_angle = cx, cy, angle

        rotated = rotate_image(self.img, angle)

        x = int(cx - width / 2)
        y = int(cy - height / 2)

        if 0 <= x and 0 <= y and x + width < w and y + height < h:
            return overlay_image(frame, rotated, x, y, width, height)

        return frame