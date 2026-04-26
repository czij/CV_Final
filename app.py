from flask import Flask, Response
import cv2

from detector import FaceDetector
from classes.glasses import GlassesTryOn
from classes.hat import HatTryOn
from classes.earring import EarringTryOn
from overlay import apply_face_occlusion

app = Flask(__name__)

# ===== 摄像头 =====
cap = cv2.VideoCapture(0)

# ===== 初始化 =====
detector = FaceDetector()

# ===== 默认状态 =====
glasses_id = 1
hat_id = 5
earring_id = 2

show_glasses = True
show_hat = True
show_earring = True

hat_scale = 3.0

# ===== 加载资源 =====
def load_assets():
    global glasses, hat, earring

    glasses = GlassesTryOn(f"assets/glasses/{glasses_id}.png")
    hat = HatTryOn(f"assets/hat/{hat_id}.png")
    earring = EarringTryOn(
        f"assets/earring/{earring_id}_left.png",
        f"assets/earring/{earring_id}_right.png"
    )

load_assets()

# ===== 视频流 =====
def generate_frames():
    global hat_scale

    while True:
        success, frame = cap.read()
        if not success:
            break

        # ⭐ 镜像（需要时取消注释）
        # frame = cv2.flip(frame, 1)

        original_frame = frame.copy()
        landmarks = detector.get_landmarks(frame)

        if landmarks:

            # 耳环（底层 + 遮挡）
            if show_earring:
                frame = earring.apply(frame, landmarks)
                frame = apply_face_occlusion(frame, original_frame, landmarks)

            # 眼镜
            if show_glasses:
                frame = glasses.apply(frame, landmarks)

            # 帽子（最上）
            if show_hat:
                frame = hat.apply(frame, landmarks, hat_scale)

        # 编码成 jpg
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ===== 路由 =====

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return """
    <html>
    <body>
        <h2>Virtual Try-On</h2>

        <img src="/video" width="640"><br><br>

        <button onclick="fetch('/toggle/glasses')">Glasses</button>
        <button onclick="fetch('/toggle/hat')">Hat</button>
        <button onclick="fetch('/toggle/earring')">Earring</button>

        <br><br>

        Glasses:
        <button onclick="fetch('/change/glasses/1')">1</button>
        <button onclick="fetch('/change/glasses/2')">2</button>
        <button onclick="fetch('/change/glasses/3')">3</button>

        <br><br>

        Hat:
        <button onclick="fetch('/change/hat/1')">1</button>
        <button onclick="fetch('/change/hat/2')">2</button>
        <button onclick="fetch('/change/hat/3')">3</button>
        <button onclick="fetch('/change/hat/4')">4</button>
        <button onclick="fetch('/change/hat/5')">5</button>

        <br><br>

        Earring:
        <button onclick="fetch('/change/earring/1')">1</button>
        <button onclick="fetch('/change/earring/2')">2</button>
        <button onclick="fetch('/change/earring/3')">3</button>

        <br><br>

        Hat Size:
        <button onclick="fetch('/hat_scale/up')">+</button>
        <button onclick="fetch('/hat_scale/down')">-</button>

    </body>
    </html>
    """

# ===== 控制接口 =====

@app.route('/toggle/<item>')
def toggle(item):
    global show_glasses, show_hat, show_earring

    if item == "glasses":
        show_glasses = not show_glasses
    elif item == "hat":
        show_hat = not show_hat
    elif item == "earring":
        show_earring = not show_earring

    return "OK"

@app.route('/change/<item>/<int:id>')
def change(item, id):
    global glasses_id, hat_id, earring_id

    if item == "glasses":
        glasses_id = id
    elif item == "hat":
        hat_id = id
    elif item == "earring":
        earring_id = id

    load_assets()
    return "OK"

@app.route('/hat_scale/<action>')
def adjust_hat(action):
    global hat_scale

    if action == "up":
        hat_scale += 0.2
    else:
        hat_scale = max(1.0, hat_scale - 0.2)

    return "OK"

# ===== 启动 =====
if __name__ == "__main__":
    app.run(debug=True)