import os
import cv2
import numpy as np
from types import SimpleNamespace

# Detector using OpenCV DNN + Facemark LBF
# Expects model files under assets/models/
DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "assets", "models")
FACE_PROTO = os.path.join(DEFAULT_MODEL_DIR, "deploy.prototxt")
FACE_MODEL = os.path.join(DEFAULT_MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
LBF_MODEL = os.path.join(DEFAULT_MODEL_DIR, "lbfmodel.yaml")


class Landmark(SimpleNamespace):
    # Simple object with normalized x,y attributes
    pass


class LandmarksProxy:
    """A minimal MediaPipe-like proxy providing .landmark list access.
    We create a list of length 468 and fill only indices we can approximate from 68-point output.
    """
    def __init__(self, mapping, img_w, img_h, lm68=None):
        # initialize with zeros to avoid index errors in existing code
        self.landmark = [Landmark(x=0.0, y=0.0) for _ in range(468)]
        for idx, (px, py) in mapping.items():
            # normalize and clamp
            nx = float(px) / float(img_w)
            ny = float(py) / float(img_h)
            nx = min(max(nx, 0.0), 1.0)
            ny = min(max(ny, 0.0), 1.0)
            self.landmark[idx].x = nx
            self.landmark[idx].y = ny

        # optionally expose the original 68-point landmarks normalized (for visualization)
        if lm68 is not None:
            self.lm68 = []
            for (px, py) in lm68:
                nx = float(px) / float(img_w)
                ny = float(py) / float(img_h)
                nx = min(max(nx, 0.0), 1.0)
                ny = min(max(ny, 0.0), 1.0)
                self.lm68.append(Landmark(x=nx, y=ny))
        else:
            self.lm68 = None

    def __bool__(self):
        # truthy if any non-zero landmark
        for lm in self.landmark:
            if lm.x != 0.0 or lm.y != 0.0:
                return True
        return False


class FaceDetector:
    def __init__(self, model_dir=None, conf_threshold=0.5):
        model_dir = model_dir or DEFAULT_MODEL_DIR
        self.conf_threshold = conf_threshold

        proto = os.path.join(model_dir, os.path.basename(FACE_PROTO))
        model = os.path.join(model_dir, os.path.basename(FACE_MODEL))
        lbf = os.path.join(model_dir, os.path.basename(LBF_MODEL))

        # load face detection DNN
        if not os.path.exists(proto) or not os.path.exists(model):
            raise FileNotFoundError(
                f"Face detection models not found in {model_dir}.\n" \
                "Please download deploy.prototxt and res10_300x300_ssd_iter_140000.caffemodel " \
                "and place them in assets/models/"
            )
        self.net = cv2.dnn.readNetFromCaffe(proto, model)

        # load facemark LBF
        if not os.path.exists(lbf):
            raise FileNotFoundError(
                f"Facemark LBF model not found at {lbf}.\n" \
                "Please download lbfmodel.yaml from opencv_contrib and place it in assets/models/"
            )

        # create facemark (requires opencv-contrib)
        if not hasattr(cv2.face, 'createFacemarkLBF'):
            raise RuntimeError("opencv-contrib-python is required (cv2.face.createFacemarkLBF missing)")

        self.facemark = cv2.face.createFacemarkLBF()
        self.facemark.loadModel(lbf)

    def _detect_face_bbox(self, frame):
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), [104.0, 177.0, 123.0], False, False)
        self.net.setInput(blob)
        detections = self.net.forward()

        best_box = None
        best_conf = 0.0
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            if conf > self.conf_threshold and conf > best_conf:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (x1, y1, x2, y2) = box.astype('int')
                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w - 1, x2)
                y2 = min(h - 1, y2)
                best_conf = conf
                best_box = (x1, y1, x2 - x1, y2 - y1)  # x, y, w, h

        return best_box

    def get_landmarks(self, frame):
        # returns a LandmarksProxy or None
        img = frame.copy()
        h, w = img.shape[:2]

        bbox = self._detect_face_bbox(img)
        if bbox is None:
            return None

        x, y, bw, bh = bbox
        # facemark.fit expects a numpy array (N,4) of face rects (x,y,w,h)
        rects = np.array([[x, y, bw, bh]], dtype=np.int32)

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        ok, landmarks_list = self.facemark.fit(gray, rects)
        if not ok or landmarks_list is None:
            return None

        # facemark may return different container/shape types depending on OpenCV build.
        # Normalize to a (M,2) array then pick the first 68 points if available.
        lm_arr = np.array(landmarks_list)
        try:
            lm_flat = lm_arr.reshape(-1, 2)
        except Exception:
            return None

        if lm_flat.shape[0] < 68:
            return None

        lm68 = lm_flat[:68]

        # build mapping from MediaPipe-like indices used by your classes to 68-point coords
        mapping = {}

        # helper: compute mean of points
        def mean_points(idxs):
            pts = [lm68[i] for i in idxs]
            arr = np.array(pts)
            mx = float(arr[:, 0].mean())
            my = float(arr[:, 1].mean())
            return mx, my

        # MediaPipe index 33 ~ left eye outer/center -> use average of left eye points 36-39
        lx, ly = mean_points([36, 37, 38, 39])
        mapping[33] = (lx, ly)

        # MediaPipe index 263 ~ right eye center -> use average of 42-45
        rx, ry = mean_points([42, 43, 44, 45])
        mapping[263] = (rx, ry)

        # MediaPipe index 10 (forehead) -> approximate from point 27 (nose bridge top) moved up
        nx, ny = float(lm68[27][0]), float(lm68[27][1])
        face_h = bh
        fy = ny - face_h * 0.18  # move up approx 18% of face bbox height
        fy = max(0.0, fy)
        mapping[10] = (nx, fy)

        # MediaPipe ear approximations: left ear ~ point 0, right ear ~ point 16
        lx_ear_x, lx_ear_y = float(lm68[0][0]), float(lm68[0][1])
        rx_ear_x, rx_ear_y = float(lm68[16][0]), float(lm68[16][1])
        mapping[234] = (lx_ear_x, lx_ear_y)
        mapping[454] = (rx_ear_x, rx_ear_y)

        # Also provide nose tip in case some classes use it (map MP 1..)
        nose_x, nose_y = float(lm68[30][0]), float(lm68[30][1])
        mapping[1] = (nose_x, nose_y)

        # Return face landmarks proxy and None for pose (to match prior MediaPipe API)
        return LandmarksProxy(mapping, w, h, lm68=lm68), None