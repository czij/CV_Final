import cv2
from detector import FaceDetector
from classes.glasses import GlassesTryOn
from classes.hat import HatTryOn
from classes.earring import EarringTryOn
from classes.necklace import NecklaceTryOn
from overlay import apply_face_occlusion
import ui

cap = cv2.VideoCapture(0)
detector = FaceDetector()

WINDOW_NAME = "Virtual Try-On"

MIRROR = False  # 想镜像就改成 True

# Remove local UI state; use ui module instead
def load_objects():
    global hat, glasses, earring, necklace

    hat = HatTryOn(f"assets/hat/{ui.current_style['hat']}.png")
    glasses = GlassesTryOn(f"assets/glasses/{ui.current_style['glasses']}.png")
    earring = EarringTryOn(
        f"assets/earring/{ui.current_style['earring']}_left.png",
        f"assets/earring/{ui.current_style['earring']}_right.png"
    )
    necklace = NecklaceTryOn(f"assets/necklace/{ui.current_style['necklace']}.png")


load_objects()

# initialize UI window and set mouse callback via ui module
ui.init_ui(WINDOW_NAME, load_objects)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if MIRROR:
        frame = cv2.flip(frame, 1)

    original_frame = frame.copy()

    face_landmarks, pose_landmarks = detector.get_landmarks(frame)

    if pose_landmarks and ui.show_items["necklace"]:
        frame = necklace.apply(
            frame,
            pose_landmarks,
            scale=ui.params["necklace"]["size"],
            y_offset=ui.params["necklace"]["height"]
        )

    if face_landmarks:
        if ui.show_items["earring"]:
            frame = earring.apply(
                frame,
                face_landmarks,
                scale=ui.params["earring"]["size"],
                y_offset=ui.params["earring"]["height"],
                x_offset=ui.params["earring"]["x"]
            )
            frame = apply_face_occlusion(frame, original_frame, face_landmarks)

        if ui.show_items["glasses"]:
            frame = glasses.apply(
                frame,
                face_landmarks,
                scale=ui.params["glasses"]["size"],
                y_offset=ui.params["glasses"]["height"]
            )

        if ui.show_items["hat"]:
            frame = hat.apply(
                frame,
                face_landmarks,
                scale=ui.params["hat"]["size"],
                y_offset=ui.params["hat"]["height"]
            )

    ui.draw_ui(frame)

    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()