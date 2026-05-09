import cv2
from detector import FaceDetector
from classes.glasses import GlassesTryOn
from classes.hat import HatTryOn
from classes.earring import EarringTryOn
from classes.necklace import NecklaceTryOn
from overlay import apply_face_occlusion

cap = cv2.VideoCapture(0)
detector = FaceDetector()

WINDOW_NAME = "Virtual Try-On"

MIRROR = False  # 想镜像就改成 True

styles = {
    "hat": [1, 2, 3, 4, 5],
    "glasses": [1, 2, 3],
    "earring": [1, 2, 3],
    "necklace": [1, 2, 3],
}

current_style = {
    "hat": 5,
    "glasses": 3,
    "earring": 2,
    "necklace": 3,
}

params = {
    "hat": {"size": 3.0, "height": 0, "x": 0},
    "glasses": {"size": 1.0, "height": 0, "x": 0},
    "earring": {"size": 1.0, "height": 0, "x": 0},
    "necklace": {"size": 1.0, "height": 0, "x": 0},
}

show_items = {
    "hat": True,
    "glasses": True,
    "earring": True,
    "necklace": True,
}

selected_item = "hat"
expanded_item = None
buttons = []


def load_objects():
    global hat, glasses, earring, necklace

    hat = HatTryOn(f"assets/hat/{current_style['hat']}.png")
    glasses = GlassesTryOn(f"assets/glasses/{current_style['glasses']}.png")
    earring = EarringTryOn(
        f"assets/earring/{current_style['earring']}_left.png",
        f"assets/earring/{current_style['earring']}_right.png"
    )
    necklace = NecklaceTryOn(f"assets/necklace/{current_style['necklace']}.png")


load_objects()


def add_button(frame, label, x, y, w, h, action, active=False):
    global buttons

    overlay = frame.copy()
    color = (70, 70, 70)

    if active:
        color = (180, 110, 40)

    cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    cv2.rectangle(frame, (x, y), (x + w, y + h), (230, 230, 230), 2)
    cv2.putText(frame, label, (x + 12, y + 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

    buttons.append((x, y, w, h, action))


def draw_ui(frame):
    global buttons
    buttons = []

    h, w, _ = frame.shape

    left_x = 40
    start_y = h - 390
    bw = 230
    bh = 55
    gap = 12

    items = ["hat", "glasses", "earring", "necklace"]

    y = start_y
    for item in items:
        label = f"{item.capitalize()}"

        add_button(frame, label, left_x, y, bw, bh,
                   ("select", item), active=(selected_item == item))

        y += bh + 5

        if expanded_item == item:
            # ON / OFF 开关
            add_button(frame, "ON", left_x + 15, y, 80, 42,
                       ("toggle", item, True),
                       active=show_items[item])

            add_button(frame, "OFF", left_x + 110, y, 90, 42,
                       ("toggle", item, False),
                       active=not show_items[item])

            y += 50

            # 款式选择
            sx = left_x + 15
            for sid in styles[item]:
                add_button(frame, str(sid), sx, y, 45, 42,
                           ("style", item, sid),
                           active=(current_style[item] == sid))
                sx += 55

            y += 48

        y += gap

    right_x = w - 430
    right_y = h - 260

    cv2.putText(frame, f"Adjusting: {selected_item.capitalize()}",
                (right_x, right_y - 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    rows = [
        ("Size", "size"),
        ("Height", "height"),
        ("Left/Right", "x"),
    ]

    for i, (label, key) in enumerate(rows):
        y = right_y + i * 70

        cv2.putText(frame, label, (right_x, y + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2)

        # 改成更直觉：左边 +，右边 -
        add_button(frame, "+", right_x + 190, y, 60, 50,
                   ("adjust", key, 1))

        add_button(frame, "-", right_x + 270, y, 60, 50,
                   ("adjust", key, -1))


def handle_click(event, x, y, flags, param):
    global selected_item, expanded_item

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    for bx, by, bw, bh, action in buttons:
        if bx <= x <= bx + bw and by <= y <= by + bh:

            if action[0] == "select":
                item = action[1]
                selected_item = item
                expanded_item = item if expanded_item != item else None

            elif action[0] == "toggle":
                item, value = action[1], action[2]
                show_items[item] = value
                selected_item = item

            elif action[0] == "style":
                item, sid = action[1], action[2]
                current_style[item] = sid
                selected_item = item
                load_objects()

            elif action[0] == "adjust":
                key, direction = action[1], action[2]

                if key == "size":
                    params[selected_item]["size"] += 0.1 * direction
                    params[selected_item]["size"] = max(
                        0.2, params[selected_item]["size"]
                    )

                elif key == "height":
                    # + = 往上，- = 往下
                    params[selected_item]["height"] -= 8 * direction

                elif key == "x":
                    # + = 往右，- = 往左
                    params[selected_item]["x"] += 8 * direction

            break


cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
cv2.setMouseCallback(WINDOW_NAME, handle_click)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if MIRROR:
        frame = cv2.flip(frame, 1)

    original_frame = frame.copy()

    face_landmarks, pose_landmarks = detector.get_landmarks(frame)

    if pose_landmarks and show_items["necklace"]:
        frame = necklace.apply(
            frame,
            pose_landmarks,
            scale=params["necklace"]["size"],
            y_offset=params["necklace"]["height"]
        )

    if face_landmarks:
        if show_items["earring"]:
            frame = earring.apply(
                frame,
                face_landmarks,
                scale=params["earring"]["size"],
                y_offset=params["earring"]["height"],
                x_offset=params["earring"]["x"]
            )
            frame = apply_face_occlusion(frame, original_frame, face_landmarks)

        if show_items["glasses"]:
            frame = glasses.apply(
                frame,
                face_landmarks,
                scale=params["glasses"]["size"],
                y_offset=params["glasses"]["height"]
            )

        if show_items["hat"]:
            frame = hat.apply(
                frame,
                face_landmarks,
                scale=params["hat"]["size"],
                y_offset=params["hat"]["height"]
            )

    draw_ui(frame)

    cv2.imshow(WINDOW_NAME, frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()