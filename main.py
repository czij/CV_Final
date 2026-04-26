import cv2
from detector import FaceDetector
from classes.glasses import GlassesTryOn
from classes.hat import HatTryOn
from classes.shirt import ShirtTryOn
from classes.earring import EarringTryOn
from overlay import apply_face_occlusion

cap = cv2.VideoCapture(0)

detector = FaceDetector()
glasses = GlassesTryOn("assets/glasses/3.png")
hat = HatTryOn("assets/hat/5.png")
shirt = ShirtTryOn("assets/shirt/1.png")
earring = EarringTryOn("assets/earring/2_left.png", "assets/earring/2_right.png")

# ===== 开关 =====
show_glasses = True
show_hat = True
show_shirt = False
show_earring = True

# ⭐ 动态参数
hat_scale = 3.0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 保存原图（用于遮挡）
    original_frame = frame.copy()

    landmarks = detector.get_landmarks(frame)

    # ===== 应用顺序 =====
    if landmarks:

        # 耳环（最底 + 遮挡）
        if show_earring:
            frame = earring.apply(frame, landmarks)
            frame = apply_face_occlusion(frame, original_frame, landmarks)

        # 眼镜
        if show_glasses:
            frame = glasses.apply(frame, landmarks)

        # 帽子（最上）
        if show_hat:
            frame = hat.apply(frame, landmarks, hat_scale)

    # 衣服
    if show_shirt:
        frame = shirt.apply(frame)

    # ===== UI =====
    cv2.putText(frame, f"Hat: {'ON' if show_hat else 'OFF'}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.putText(frame, f"Glasses: {'ON' if show_glasses else 'OFF'}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.putText(frame, f"Shirt: {'ON' if show_shirt else 'OFF'}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.putText(frame, f"Earring: {'ON' if show_earring else 'OFF'}", (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    # ⭐ 显示参数
    cv2.putText(frame, f"Hat Scale: {hat_scale:.2f}", (20, 200),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("Virtual Try-On", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break
    elif key == ord('1'):
        show_glasses = not show_glasses
    elif key == ord('2'):
        show_hat = not show_hat
    elif key == ord('3'):
        show_shirt = not show_shirt
    elif key == ord('4'):
        show_earring = not show_earring

    # ⭐ 动态调帽子大小
    elif key == ord('='):
        hat_scale += 0.1
    elif key == ord('-'):
        hat_scale = max(1.0, hat_scale - 0.1)

cap.release()
cv2.destroyAllWindows()