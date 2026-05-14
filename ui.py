import cv2
import json
import os
import time
import numpy as np
import subprocess
import sys

CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")
ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")
PREVIEW_SIZE = 64
preview_thumb = None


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


def load_asset_thumbnail(classname, style_id, size=PREVIEW_SIZE):
    """Load asset image (preserve alpha) and return a square BGRA thumbnail centered on transparent background."""
    if not classname:
        return None
    out_dir = os.path.join(ASSETS_DIR, classname)
    if classname == 'earring':
        # prefer left variant
        candidates = [f"{style_id}_left.png", f"{style_id}_right.png"]
    else:
        candidates = [f"{style_id}.png"]
    img = None
    for fn in candidates:
        p = os.path.join(out_dir, fn)
        if os.path.exists(p):
            img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if img is not None:
                break
    if img is None:
        return None
    # ensure BGRA
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        b, g, r = cv2.split(img)
        alpha = np.ones_like(b, dtype=np.uint8) * 255
        img = cv2.merge([b, g, r, alpha])
    elif img.shape[2] == 4:
        pass
    h, w = img.shape[:2]
    scale = float(size) / max(w, h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    thumb = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    ox = (size - new_w) // 2
    oy = (size - new_h) // 2
    canvas[oy:oy+new_h, ox:ox+new_w] = thumb
    return canvas


def create_thumbnail_from_rgba(rgba_bgr, size=PREVIEW_SIZE):
    """Create a BGRA thumbnail from a BGR or BGRA image (rgba_bgr may be BGR or BGRA)."""
    if rgba_bgr is None:
        return None
    img = rgba_bgr.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        b, g, r = cv2.split(img)
        alpha = np.ones_like(b, dtype=np.uint8) * 255
        img = cv2.merge([b, g, r, alpha])
    # resize while keeping aspect ratio
    h, w = img.shape[:2]
    scale = float(size) / max(w, h) if max(w, h) > 0 else 1.0
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    thumb = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 4), dtype=np.uint8)
    ox = (size - new_w) // 2
    oy = (size - new_h) // 2
    canvas[oy:oy+new_h, ox:ox+new_w] = thumb
    return canvas


def paste_thumbnail(frame, x, y, thumb):
    """Paste a BGRA thumbnail onto BGR frame at (x,y) with alpha compositing."""
    if thumb is None:
        return
    th, tw = thumb.shape[:2]
    fh, fw = frame.shape[:2]
    if x < 0 or y < 0 or x >= fw or y >= fh:
        return
    rw = min(tw, fw - x)
    rh = min(th, fh - y)
    if rw <= 0 or rh <= 0:
        return
    roi = frame[y:y+rh, x:x+rw]
    thumb_roi = thumb[0:rh, 0:rw]
    if thumb_roi.shape[2] == 4:
        alpha = thumb_roi[:, :, 3].astype(float) / 255.0
        inv_alpha = 1.0 - alpha
        for c in range(3):
            roi[:, :, c] = (thumb_roi[:, :, c].astype(float) * alpha + roi[:, :, c].astype(float) * inv_alpha).astype(np.uint8)
    else:
        # no alpha, simple paste
        frame[y:y+rh, x:x+rw] = thumb_roi[:, :, :3]


def load_preview_for_selected():
    global preview_thumb, selected_item, current_style
    classname = selected_item if selected_item in ['hat', 'glasses', 'earring', 'necklace', 'shirt'] else 'hat'
    sid = current_style.get(classname, 1)
    preview_thumb = load_asset_thumbnail(classname, sid, PREVIEW_SIZE)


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

    # Upload asset button placed here so it's visible (below accessory list)
    upload_y = y
    add_button(frame, "UPLOAD", left_x, upload_y, 230, 42, ("upload",), active=False)
    y += 48

    # Draw preview thumbnail to the right of the upload button
    try:
        tx = left_x + 240
        ty = upload_y
        if preview_thumb is None:
            # attempt to load current asset for selected item
            load_preview_for_selected()
        if preview_thumb is not None:
            # background box
            cv2.rectangle(frame, (tx - 6, ty - 6), (tx + PREVIEW_SIZE + 6, ty + PREVIEW_SIZE + 6), (40, 40, 40), -1)
            cv2.rectangle(frame, (tx - 6, ty - 6), (tx + PREVIEW_SIZE + 6, ty + PREVIEW_SIZE + 6), (200, 200, 200), 1)
            cv2.putText(frame, "Preview", (tx, ty - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)
            paste_thumbnail(frame, tx, ty, preview_thumb)
    except Exception:
        pass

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
                # update preview when style changes
                try:
                    load_preview_for_selected()
                except Exception:
                    pass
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
            elif action[0] == "upload":
                # open native file dialog to select image, then process and save
                pth = None
                # On macOS use native AppleScript file chooser to avoid tkinter-related crashes
                if sys.platform == 'darwin':
                    try:
                        cmd = ['osascript', '-e', 'POSIX path of (choose file with prompt "Select image" of type {"public.png","public.jpeg","public.jpg","public.tiff","public.bmp"})']
                        p = subprocess.run(cmd, capture_output=True, text=True)
                        if p.returncode == 0:
                            pth = p.stdout.strip()
                            if pth == '':
                                pth = None
                    except Exception:
                        pth = None
                else:
                    # fallback to tkinter on other platforms
                    import tkinter as tk
                    from tkinter import filedialog
                    root = tk.Tk(); root.withdraw()
                    pth = filedialog.askopenfilename(filetypes=[('Image','*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff')])
                try:
                    if pth:
                        from tools.prepare_asset import remove_white_background_bgr, save_output, ASSETS_DIR as TA_ASSETS_DIR
                        img = cv2.imread(pth, cv2.IMREAD_COLOR)
                        if img is None:
                            set_error('Failed to read image')
                        else:
                            rgba, mask = remove_white_background_bgr(img)
                            classname = selected_item if selected_item in ['hat','glasses','earring','necklace','shirt'] else 'hat'
                            style_id = current_style.get(classname, 1)
                            out_dir = os.path.join(TA_ASSETS_DIR, classname)
                            os.makedirs(out_dir, exist_ok=True)
                            # overwrite current selected style
                            if classname == 'earring':
                                # save as both left/right variants
                                out_left = os.path.join(out_dir, f"{style_id}_left.png")
                                out_right = os.path.join(out_dir, f"{style_id}_right.png")
                                save_output(rgba, out_left, crop_mask=mask, crop_padding=8)
                                save_output(rgba, out_right, crop_mask=mask, crop_padding=8)
                                set_error(f'Overwrote earring id {style_id}')
                                # create preview from rgba
                                try:
                                    preview_thumb = create_thumbnail_from_rgba(rgba, PREVIEW_SIZE)
                                except Exception:
                                    preview_thumb = None
                            else:
                                out_path = os.path.join(out_dir, f"{style_id}.png")
                                save_output(rgba, out_path, crop_mask=mask, crop_padding=8)
                                set_error(f'Overwrote {classname} id {style_id}.png')
                                try:
                                    preview_thumb = create_thumbnail_from_rgba(rgba, PREVIEW_SIZE)
                                except Exception:
                                    preview_thumb = None
                            if _change_callback:
                                _change_callback()
                finally:
                    # destroy tkinter root if it was created
                    try:
                        if 'root' in locals():
                            root.destroy()
                    except Exception:
                        pass
                save_config()
            break


def init_ui(window_name, change_callback=None):
    set_change_callback(change_callback)
    load_config()
    # load preview for current selection
    try:
        load_preview_for_selected()
    except Exception:
        pass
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
