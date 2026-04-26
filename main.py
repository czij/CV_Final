import cv2
from detector import FaceDetector
from classes.glasses import GlassesTryOn
from classes.hat import HatTryOn
from classes.shirt import ShirtTryOn

cap = cv2.VideoCapture(0)

detector = FaceDetector()
glasses = GlassesTryOn("assets/glasses/1.png")
hat = HatTryOn("assets/hat/2.png")
shirt = ShirtTryOn("assets/shirt/1.png") 


show_glasses = True
show_hat = True
show_shirt = True 

while True:
    ret, frame = cap.read()
    if not ret:
        break

    landmarks = detector.get_landmarks(frame)

    # ===== 应用（顺序很重要）=====
    if landmarks:
        if show_hat:
            frame = hat.apply(frame, landmarks)

        if show_glasses:
            frame = glasses.apply(frame, landmarks)

    # ⭐ shirt 用 pose，不依赖 face landmarks
    if show_shirt:
        frame = shirt.apply(frame)

    # ===== UI显示 =====
    cv2.putText(frame, f"Hat: {'ON' if show_hat else 'OFF'}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.putText(frame, f"Glasses: {'ON' if show_glasses else 'OFF'}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.putText(frame, f"Shirt: {'ON' if show_shirt else 'OFF'}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Virtual Try-On", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC
        break
    elif key == ord('1'):
        show_glasses = not show_glasses
    elif key == ord('2'):
        show_hat = not show_hat
    elif key == ord('3'):
        show_shirt = not show_shirt

cap.release()
cv2.destroyAllWindows()