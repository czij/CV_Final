import cv2
from detector import FaceDetector
from classes.glasses import GlassesTryOn
from classes.hat import HatTryOn
# from classes.shirt import ShirtTryOn  # 暂时不用
from classes.earring import EarringTryOn
from classes.necklace import NecklaceTryOn
from overlay import apply_face_occlusion

cap = cv2.VideoCapture(0)

detector = FaceDetector()

glasses = GlassesTryOn("assets/glasses/3.png")
hat = HatTryOn("assets/hat/5.png")
# shirt = ShirtTryOn("assets/shirt/1.png")
earring = EarringTryOn("assets/earring/2_left.png", "assets/earring/2_right.png")
necklace = NecklaceTryOn("assets/necklace/3.png")

# ===== 开关 =====
show_glasses = True
show_hat = True
show_earring = True
show_necklace = True
# show_shirt = False

# ===== 参数 =====
hat_scale = 3.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # ⭐ 镜像（需要的话打开）
    # frame = cv2.flip(frame, 1)

    original_frame = frame.copy()

    # ⭐ 现在返回两个
    face_landmarks, pose_landmarks = detector.get_landmarks(frame)

    # ===== 项链（用 pose）=====
    if pose_landmarks and show_necklace:
        frame = necklace.apply(frame, pose_landmarks)

    # ===== 脸部相关（用 face）=====
    if face_landmarks:

        if show_earring:
            frame = earring.apply(frame, face_landmarks)
            frame = apply_face_occlusion(frame, original_frame, face_landmarks)

        if show_glasses:
            frame = glasses.apply(frame, face_landmarks)

        if show_hat:
            frame = hat.apply(frame, face_landmarks, hat_scale)

    # ===== UI =====
    cv2.putText(frame, f"Hat: {'ON' if show_hat else 'OFF'}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Glasses: {'ON' if show_glasses else 'OFF'}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.putText(frame, f"Earring: {'ON' if show_earring else 'OFF'}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, f"Necklace: {'ON' if show_necklace else 'OFF'}", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.putText(frame, f"Hat Scale: {hat_scale:.2f}", (20, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Virtual Try-On", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break
    elif key == ord('1'):
        show_glasses = not show_glasses
    elif key == ord('2'):
        show_hat = not show_hat
    elif key == ord('4'):
        show_earring = not show_earring
    elif key == ord('5'):
        show_necklace = not show_necklace
    elif key == ord('='):
        hat_scale += 0.1
    elif key == ord('-'):
        hat_scale = max(1.0, hat_scale - 0.1)

cap.release()
cv2.destroyAllWindows()