import numpy as np
import cv2
from utils import smooth
from overlay import overlay_image

class NecklaceTryOn:
    def __init__(self, path):
        self.img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if self.img is None:
            raise ValueError("❌ Necklace image not found!")

        self.prev_cx = None
        self.prev_cy = None

    def apply(self, frame, landmarks):
        h, w, _ = frame.shape

        # 肩膀点
        left_shoulder = landmarks.landmark[11]
        right_shoulder = landmarks.landmark[12]

        x1, y1 = int(left_shoulder.x * w), int(left_shoulder.y * h)
        x2, y2 = int(right_shoulder.x * w), int(right_shoulder.y * h)

        # 中心
        cx = (x1 + x2) // 2
        cy = int((y1 + y2) / 2)

        # 宽度（跟肩宽）
        dist = int(np.hypot(x2 - x1, y2 - y1))
        width = int(dist * 0.6)

        ih, iw = self.img.shape[:2]
        height = int(width * ih / iw)

        # ⭐ 往上贴脖子
        cy = cy - int(height * 0.5)

        # 平滑
        cx = smooth(self.prev_cx, cx)
        cy = smooth(self.prev_cy, cy)

        self.prev_cx, self.prev_cy = cx, cy

        x = int(cx - width / 2)
        y = int(cy)

        # 防越界
        if x < w and y < h and x + width > 0 and y + height > 0:
            try:
                frame = overlay_image(frame, self.img, x, y, width, height)
            except:
                pass

        return frame