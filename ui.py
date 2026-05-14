import cv2
import json
import os

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")


# UI state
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

show_landmarks = False
use_enhancement = True
# enhancement visualization flags used by main.py
enhance_grayscale = False
use_enhancement_max = False

selected_item = "hat"
expanded_item = None
buttons = []

_change_callback = None
error_message = None


def load_config():
    global current_style, params, show_items, show_landmarks, use_enhancement, enhance_grayscale, use_enhancement_max
    if not os.path.exists(CONFIG_PATH):
        return
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    if 'current_style' in cfg:
        current_style.update(cfg['current_style'])
    if 'params' in cfg:
        for k, v in cfg['params'].items():
            if k in params:
                params[k].update(v)
    if 'show_items' in cfg:
        show_items.update(cfg['show_items'])
    if 'show_landmarks' in cfg:
        show_landmarks = bool(cfg['show_landmarks'])
    if 'use_enhancement' in cfg:
        use_enhancement = bool(cfg['use_enhancement'])
    if 'enhance_grayscale' in cfg:
        enhance_grayscale = bool(cfg['enhance_grayscale'])
    if 'use_enhancement_max' in cfg:
        use_enhancement_max = bool(cfg['use_enhancement_max'])


def save_config():
    cfg = {
        'current_style': current_style,
        'params': params,
        'show_items': show_items,
        'show_landmarks': show_landmarks,
        'use_enhancement': use_enhancement,
        'enhance_grayscale': enhance_grayscale,
        'use_enhancement_max': use_enhancement_max,
    }
    with open(CONFIG_PATH, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def set_error(msg):
    global error_message
    error_message = str(msg) if msg else None


def set_change_callback(cb):
    global _change_callback
    _change_callback = cb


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
    if error_message:
        cv2.putText(frame, f"ERROR: {error_message}", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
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
            add_button(frame, "ON", left_x + 15, y, 80, 42,
                       ("toggle", item, True),
                       active=show_items[item])
            add_button(frame, "OFF", left_x + 110, y, 90, 42,
                       ("toggle", item, False),
                       active=not show_items[item])
            y += 50
            sx = left_x + 15
            for sid in styles[item]:
                add_button(frame, str(sid), sx, y, 45, 42,
                           ("style", item, sid),
                           active=(current_style[item] == sid))
                sx += 55
            y += 48
        y += gap
    add_button(frame, "LM ON", left_x, y, 110, 42,
               ("toggle_landmarks", True),
               active=show_landmarks)
    add_button(frame, "LM OFF", left_x + 125, y, 110, 42,
               ("toggle_landmarks", False),
               active=not show_landmarks)
    y += 60
    add_button(frame, "ENH ON", left_x, y, 110, 42,
               ("toggle_enhance", True),
               active=use_enhancement)
    add_button(frame, "ENH OFF", left_x + 125, y, 110, 42,
               ("toggle_enhance", False),
               active=not use_enhancement)
    y += 60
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
                save_config()
            elif action[0] == "toggle_landmarks":
                value = action[1]
                global show_landmarks
                show_landmarks = bool(value)
                save_config()
            elif action[0] == "toggle_enhance":
                value = action[1]
                global use_enhancement
                use_enhancement = bool(value)
                save_config()
            elif action[0] == "style":
                item, sid = action[1], action[2]
                current_style[item] = sid
                selected_item = item
                if _change_callback:
                    _change_callback()
                save_config()
            elif action[0] == "adjust":
                key, direction = action[1], action[2]
                if key == "size":
                    params[selected_item]["size"] += 0.1 * direction
                    params[selected_item]["size"] = max(
                        0.2, params[selected_item]["size"]
                    )
                elif key == "height":
                    params[selected_item]["height"] -= 8 * direction
                elif key == "x":
                    params[selected_item]["x"] += 8 * direction
                save_config()
            break


def init_ui(window_name, change_callback=None):
    set_change_callback(change_callback)
    load_config()
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, handle_click)


def draw_landmarks(frame, landmarks, color=(0, 220, 0)):
    """Draw normalized landmarks onto the frame.
    If the detector provides lm68 (list of 68 normalized points), draw those.
    Otherwise draw non-zero entries from landmarks.landmark (MediaPipe-like proxy).
    """
    if not landmarks:
        return
    h, w = frame.shape[:2]
    if hasattr(landmarks, 'lm68') and landmarks.lm68:
        for i, lm in enumerate(landmarks.lm68):
            lx = float(lm.x); ly = float(lm.y)
            px = int(lx * w); py = int(ly * h)
            cv2.circle(frame, (px, py), 3, color, -1)
        return
    for lm in landmarks.landmark:
        lx = float(lm.x); ly = float(lm.y)
        if lx == 0.0 and ly == 0.0:
            continue
        px = int(lx * w); py = int(ly * h)
        cv2.circle(frame, (px, py), 2, color, -1)
