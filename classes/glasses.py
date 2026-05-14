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
        # rotation cache to avoid recomputing rotated image every frame
        self._rotated_cache = None
        self._cache_angle = None

    def _normalize_angle(self, ang):
        # normalize to [-180, 180)
        a = (ang + 180.0) % 360.0 - 180.0
        return a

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

        width = int(smooth(self.prev_width, raw_width))
        height = int(smooth(self.prev_height, raw_height))

        self.prev_width = float(width)
        self.prev_height = float(height)

        # compute raw angle and normalize
        raw_angle = -np.degrees(np.arctan2(y2 - y1, x2 - x1))
        curr_angle = self._normalize_angle(raw_angle)

        # smooth angle while handling wrap-around (e.g. -179 <-> 179)
        if self.prev_angle is None:
            angle = curr_angle
        else:
            # compute minimal signed difference
            diff = self._normalize_angle(curr_angle - self.prev_angle)
            # if the difference is unreasonably large, ignore this update (likely landmark swap)
            if abs(diff) > 90:
                angle = self.prev_angle
            else:
                # alpha chosen to favor previous value (similar to smooth)
                alpha_ang = 0.6
                angle = float(self.prev_angle + (1.0 - alpha_ang) * diff)

        # early discard if tilt too extreme
        if abs(angle) > 40:
            return frame

        cx = int(smooth(self.prev_cx, cx))
        cy = int(smooth(self.prev_cy, cy))

        self.prev_cx, self.prev_cy, self.prev_angle = cx, cy, angle

        # rotate only if angle changed sufficiently
        if self._cache_angle is None or abs(angle - self._cache_angle) > 0.5:
            self._rotated_cache = rotate_image(self.img, angle, method='nearest')
            self._cache_angle = angle
        rotated = self._rotated_cache

        x = int(cx - width / 2)
        y = int(cy - height / 2)

        if 0 <= x and 0 <= y and x + width < w and y + height < h:
            return overlay_image(frame, rotated, x, y, width, height)

        return frame