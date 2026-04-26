import cv2
import numpy as np

def overlay_image(bg, overlay, x, y, w, h):
    overlay_resized = cv2.resize(overlay, (w, h))

    if overlay_resized.shape[2] == 4:
        alpha = overlay_resized[:, :, 3] / 255.0
        for c in range(3):
            bg[y:y+h, x:x+w, c] = (
                alpha * overlay_resized[:, :, c] +
                (1 - alpha) * bg[y:y+h, x:x+w, c]
            )
    else:
        bg[y:y+h, x:x+w] = overlay_resized[:, :, :3]

    return bg



FACE_OVAL = [
10, 338, 297, 332, 284, 251, 389, 356,
454, 323, 361, 288, 397, 365, 379, 378,
400, 377, 152, 148, 176, 149, 150, 136,
172, 58, 132, 93, 234, 127, 162, 21
]

def apply_face_occlusion(frame, original_frame, landmarks):
    h, w, _ = frame.shape

    pts = []
    for i in FACE_OVAL:
        lm = landmarks.landmark[i]
        pts.append((int(lm.x * w), int(lm.y * h)))

    pts = np.array(pts, dtype=np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask, [pts], 255)

    # 把脸区域恢复成原始图（盖掉耳环）
    frame[mask == 255] = original_frame[mask == 255]

    return frame