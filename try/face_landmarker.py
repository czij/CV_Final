import cv2
import mediapipe as mp
import numpy as np
import matplotlib.pyplot as plt

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import drawing_utils
from mediapipe.tasks.python.vision import drawing_styles

# ======================
# 1. 可视化函数（保留你的）
# ======================
def draw_landmarks_on_image(rgb_image, detection_result):
    face_landmarks_list = detection_result.face_landmarks
    annotated_image = np.copy(rgb_image)

    for face_landmarks in face_landmarks_list:
        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_tesselation_style())

        drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=face_landmarks,
            connections=vision.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=drawing_styles.get_default_face_mesh_contours_style())

    return annotated_image


# ======================
# 2. 加载模型（本地文件）
# ======================
model_path = "face_landmarker.task"  # 你需要手动下载

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.FaceLandmarkerOptions(
    base_options=base_options,
    num_faces=1
)

detector = vision.FaceLandmarker.create_from_options(options)

# ======================
# 3. 读取图片（本地）
# ======================
image_path = "image.png"  # 你自己准备一张图片
image = mp.Image.create_from_file(image_path)

# ======================
# 4. 推理
# ======================
result = detector.detect(image)

# ======================
# 5. 可视化
# ======================
annotated = draw_landmarks_on_image(image.numpy_view(), result)

# ⚠️ 本地显示方式（替换 cv2_imshow）
cv2.imshow("Result", cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))
cv2.waitKey(0)
cv2.destroyAllWindows()