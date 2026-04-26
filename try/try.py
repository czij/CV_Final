import cv2
import mediapipe as mp
import numpy as np

# 初始化 MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)

# 读取贴图
overlay_img = cv2.imread("glasses1.png", cv2.IMREAD_UNCHANGED)

# 摄像头
cap = cv2.VideoCapture(0)

# ===== 平滑变量 =====
prev_cx, prev_cy, prev_angle = None, None, None

def rotate_image(img, angle):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR)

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

while True:
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:

            # ===== 只用眼睛 =====
            left_eye = face_landmarks.landmark[33]
            right_eye = face_landmarks.landmark[263]

            x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
            x2, y2 = int(right_eye.x * w), int(right_eye.y * h)

            # ===== 中心点 =====
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # ===== 眼距 =====
            dist = int(np.hypot(x2 - x1, y2 - y1))

            glasses_width = int(dist * 2.2)   # 稍微调大一点（补偿没有脸宽）
            glasses_height = int(glasses_width * overlay_img.shape[0] / overlay_img.shape[1])

            # ===== 角度 =====
            angle = -np.degrees(np.arctan2(y2 - y1, x2 - x1))

            # ===== 限制角度（防侧脸乱）=====
            if abs(angle) > 40:
                continue

            # ===== 平滑（关键）=====
            if prev_cx is not None:
                cx = int(0.7 * prev_cx + 0.3 * cx)
                cy = int(0.7 * prev_cy + 0.3 * cy)
                angle = 0.7 * prev_angle + 0.3 * angle

            prev_cx, prev_cy, prev_angle = cx, cy, angle

            # ===== 旋转 =====
            rotated_overlay = rotate_image(overlay_img, angle)

            x = int(cx - glasses_width / 2)
            y = int(cy - glasses_height / 2)

            # ===== 边界保护 =====
            if 0 <= x < w and 0 <= y < h and x + glasses_width < w and y + glasses_height < h:
                frame = overlay_image(frame, rotated_overlay, x, y, glasses_width, glasses_height)

    else:
        # ===== fallback（不闪）=====
        if prev_cx is not None:
            x = int(prev_cx - glasses_width / 2)
            y = int(prev_cy - glasses_height / 2)
            rotated_overlay = rotate_image(overlay_img, prev_angle)

            if 0 <= x < w and 0 <= y < h and x + glasses_width < w and y + glasses_height < h:
                frame = overlay_image(frame, rotated_overlay, x, y, glasses_width, glasses_height)

    cv2.imshow("Virtual Try-On", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()