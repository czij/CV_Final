import cv2
import numpy as np
import mediapipe as mp
from utils import smooth, rotate_image
from overlay import overlay_image

class ShirtTryOn:
    def __init__(self, path):
        self.img = cv2.imread(path, cv2.IMREAD_UNCHANGED)

        self.prev_cx = None
        self.prev_cy = None
        self.prev_angle = None
        self.prev_width = None


        self.pose = mp.solutions.pose.Pose()

    def apply(self, frame):
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        if not result.pose_landmarks:
            return frame

        lm = result.pose_landmarks.landmark


        left_shoulder = lm[11]
        right_shoulder = lm[12]

        x1, y1 = int(left_shoulder.x * w), int(left_shoulder.y * h)
        x2, y2 = int(right_shoulder.x * w), int(right_shoulder.y * h)


        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2


        dist = int(np.hypot(x2 - x1, y2 - y1))
        raw_width = int(dist * 2.2)


        if self.prev_width is None:
            shirt_width = raw_width
        else:
            shirt_width = int(0.8 * self.prev_width + 0.2 * raw_width)

        self.prev_width = shirt_width

        shirt_height = int(shirt_width * self.img.shape[0] / self.img.shape[1])

        cy = int(cy + shirt_height * 0.3)


        angle = -np.degrees(np.arctan2(y2 - y1, x2 - x1))


        cx = smooth(self.prev_cx, cx)
        cy = smooth(self.prev_cy, cy)
        angle = smooth(self.prev_angle, angle)

        self.prev_cx, self.prev_cy, self.prev_angle = cx, cy, angle


        rotated = rotate_image(self.img, angle)

        x = int(cx - shirt_width / 2)
        y = int(cy - shirt_height / 2)

        if 0 <= x < w and 0 <= y < h and x + shirt_width < w and y + shirt_height < h:
            return overlay_image(frame, rotated, x, y, shirt_width, shirt_height)

        return frame