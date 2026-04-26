import cv2
import mediapipe as mp
import numpy as np

# 初始化 MediaPipe
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)

# 读取贴图（带透明通道）
overlay_img = cv2.imread("glasses.png", cv2.IMREAD_UNCHANGED)

# 摄像头
cap = cv2.VideoCapture(0)

def overlay_image(bg, overlay, x, y, w, h):
    overlay_resized = cv2.resize(overlay, (w, h))

    if overlay_resized.shape[2] == 4:
        alpha = overlay_resized[:, :, 3] / 255.0
        for c in range(3):
            bg[y:y+h, x:x+w, c] = (
                alpha * overlay_resized[:, :, c] +
                (1 - alpha) * bg[y:y+h, x:x+w, c]
            )
    return bg

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            # 左右眼关键点
            left_eye = face_landmarks.landmark[33]
            right_eye = face_landmarks.landmark[263]

            x1, y1 = int(left_eye.x * w), int(left_eye.y * h)
            x2, y2 = int(right_eye.x * w), int(right_eye.y * h)

            # 中心点
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            # 宽度 = 两眼距离
            dist = int(np.hypot(x2 - x1, y2 - y1))

            glasses_width = int(dist * 2)
            glasses_height = int(glasses_width * overlay_img.shape[0] / overlay_img.shape[1])

            x = int(cx - glasses_width / 2)
            y = int(cy - glasses_height / 2)

            # 防止越界
            if x > 0 and y > 0 and x + glasses_width < w and y + glasses_height < h:
                frame = overlay_image(frame, overlay_img, x, y, glasses_width, glasses_height)

    cv2.imshow("Virtual Try-On", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()