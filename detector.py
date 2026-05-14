import os
import cv2
import numpy as np
from types import SimpleNamespace

DEFAULT_MODEL_DIR = os.path.join(os.path.dirname(__file__), "assets", "models")
FACE_PROTO = os.path.join(DEFAULT_MODEL_DIR, "deploy.prototxt")
FACE_MODEL = os.path.join(DEFAULT_MODEL_DIR, "res10_300x300_ssd_iter_140000.caffemodel")
LBF_MODEL = os.path.join(DEFAULT_MODEL_DIR, "lbfmodel.yaml")


class Landmark(SimpleNamespace):
    pass


class LandmarksProxy:
    def __init__(self, mapping, img_w, img_h, lm68=None):
        self.landmark = [Landmark(x=0.0, y=0.0) for _ in range(468)]
        for idx, (px, py) in mapping.items():
            nx = float(px) / float(img_w)
            ny = float(py) / float(img_h)
            nx = min(max(nx, 0.0), 1.0)
            ny = min(max(ny, 0.0), 1.0)
            self.landmark[idx].x = nx
            self.landmark[idx].y = ny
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
        for lm in self.landmark:
            if lm.x != 0.0 or lm.y != 0.0:
                return True
        return False


def _gaussian_kernel(ksize, sigma):
    # ensure odd kernel size
    if ksize % 2 == 0:
        ksize += 1
    half = ksize // 2
    x = np.arange(-half, half + 1, dtype=np.float32)
    if sigma is None or sigma <= 0:
        # heuristic similar to OpenCV default when sigma==0
        sigma = 0.3 * ((ksize - 1) * 0.5 - 1) + 0.8
    g = np.exp(-(x ** 2) / (2.0 * sigma * sigma))
    g /= g.sum()
    return g.astype(np.float32)


def _gaussian_blur(img, ksize=(3, 3), sigma=0):
    """Lightweight approximate Gaussian blur optimized for small kernels.
    - For ksize <= 5 we use a fixed separable-like kernel implemented via
      vectorized image shifts (no Python loops over pixels).
    - This is an approximation but fast and avoids heavy computation.
    """
    # normalize input
    if isinstance(ksize, int):
        kx = ky = int(ksize)
    else:
        kx, ky = ksize
    if kx <= 3 and ky <= 3:
        # 3x3 Gaussian-like kernel: [1 2 1; 2 4 2; 1 2 1] / 16
        kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0
    else:
        # 5x5 approximate Gaussian kernel
        kernel = np.array([
            [1, 4, 6, 4, 1],
            [4, 16, 24, 16, 4],
            [6, 24, 36, 24, 6],
            [4, 16, 24, 16, 4],
            [1, 4, 6, 4, 1]
        ], dtype=np.float32)
        kernel /= kernel.sum()
    kh, kw = kernel.shape
    pad_h = kh // 2
    pad_w = kw // 2
    # pad using reflect to mimic OpenCV behavior
    if img.ndim == 3:
        padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w), (0, 0)), mode='reflect').astype(np.float32)
        out = np.zeros_like(img, dtype=np.float32)
        # vectorized sum of weighted shifts: iterate over kernel positions but not per-pixel
        for i in range(kh):
            for j in range(kw):
                if kernel[i, j] == 0:
                    continue
                wgt = kernel[i, j]
                out += wgt * padded[i:i + img.shape[0], j:j + img.shape[1], :]
        return np.clip(out, 0, 255).astype(img.dtype)
    else:
        padded = np.pad(img, ((pad_h, pad_h), (pad_w, pad_w)), mode='reflect').astype(np.float32)
        out = np.zeros_like(img, dtype=np.float32)
        for i in range(kh):
            for j in range(kw):
                if kernel[i, j] == 0:
                    continue
                wgt = kernel[i, j]
                out += wgt * padded[i:i + img.shape[0], j:j + img.shape[1]]
        return np.clip(out, 0, 255).astype(img.dtype)


def _unsharp_mask(img, amount=0.7, sigma=1.0, threshold=5):
    # use the lightweight gaussian blur implementation
    blurred = _gaussian_blur(img, ksize=(3, 3), sigma=sigma)
    sharpen = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    if threshold > 0:
        gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray_img, gray_blur)
        _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
        mask3 = cv2.merge([mask, mask, mask])
        out = img.copy()
        out[mask3 == 255] = sharpen[mask3 == 255]
        return out
    return sharpen


class FaceDetector:
    def __init__(self, model_dir=None, conf_threshold=0.5):
        model_dir = model_dir or DEFAULT_MODEL_DIR
        self.conf_threshold = conf_threshold
        proto = os.path.join(model_dir, os.path.basename(FACE_PROTO))
        model = os.path.join(model_dir, os.path.basename(FACE_MODEL))
        lbf = os.path.join(model_dir, os.path.basename(LBF_MODEL))
        # load models (assume files exist)
        self.net = cv2.dnn.readNetFromCaffe(proto, model)
        self.facemark = cv2.face.createFacemarkLBF()
        self.facemark.loadModel(lbf)

    def _detect_face_bbox(self, frame, use_enhance=True):
        h, w = frame.shape[:2]
        attempts = [frame]
        if use_enhance:
            enhanced = _gaussian_blur(frame, ksize=(3, 3), sigma=0)
            enhanced = _unsharp_mask(enhanced, amount=0.8, sigma=1.0, threshold=5)
            attempts.append(enhanced)
        best_box = None
        best_conf = 0.0
        for img in attempts:
            blob = cv2.dnn.blobFromImage(img, 1.0, (300, 300), [104.0, 177.0, 123.0], False, False)
            self.net.setInput(blob)
            detections = self.net.forward()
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
                    best_box = (x1, y1, x2 - x1, y2 - y1)
            if best_conf > 0.7:
                break
        return best_box

    def get_landmarks(self, frame, use_enhance=True):
        img = frame.copy()
        h, w = img.shape[:2]
        enhanced_candidate = None
        if use_enhance:
            enhanced_candidate = _gaussian_blur(img, ksize=(3, 3), sigma=0)
            enhanced_candidate = _unsharp_mask(enhanced_candidate, amount=0.8, sigma=1.0, threshold=5)
        bbox = self._detect_face_bbox(img, use_enhance=use_enhance)
        if bbox is None:
            return None, None, enhanced_candidate
        img_for_use = img
        x, y, bw, bh = bbox
        rects = np.array([[x, y, bw, bh]], dtype=np.int32)
        gray = cv2.cvtColor(img_for_use, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        ok, landmarks_list = self.facemark.fit(gray, rects)
        lm_arr = np.array(landmarks_list)
        lm_flat = lm_arr.reshape(-1, 2)
        lm68 = lm_flat[:68]
        mapping = {}
        def mean_points(idxs):
            pts = [lm68[i] for i in idxs]
            arr = np.array(pts)
            mx = float(arr[:, 0].mean())
            my = float(arr[:, 1].mean())
            return mx, my
        lx, ly = mean_points([36, 37, 38, 39])
        mapping[33] = (lx, ly)
        rx, ry = mean_points([42, 43, 44, 45])
        mapping[263] = (rx, ry)
        nx, ny = float(lm68[27][0]), float(lm68[27][1])
        face_h = bh
        fy = ny - face_h * 0.18
        fy = max(0.0, fy)
        mapping[10] = (nx, fy)
        lx_ear_x, lx_ear_y = float(lm68[0][0]), float(lm68[0][1])
        rx_ear_x, rx_ear_y = float(lm68[16][0]), float(lm68[16][1])
        mapping[234] = (lx_ear_x, lx_ear_y)
        mapping[454] = (rx_ear_x, rx_ear_y)
        nose_x, nose_y = float(lm68[30][0]), float(lm68[30][1])
        mapping[1] = (nose_x, nose_y)

        # approximate shoulder positions based on ear x/y and face height
        # place shoulders slightly outward and well below the ear/jawline
        left_sh_x = lx_ear_x - face_h * 0.45
        left_sh_y = lx_ear_y + face_h * 0.9
        right_sh_x = rx_ear_x + face_h * 0.45
        right_sh_y = rx_ear_y + face_h * 0.9
        # clamp to image bounds
        left_sh_x = max(0.0, min(left_sh_x, float(w - 1)))
        left_sh_y = max(0.0, min(left_sh_y, float(h - 1)))
        right_sh_x = max(0.0, min(right_sh_x, float(w - 1)))
        right_sh_y = max(0.0, min(right_sh_y, float(h - 1)))
        mapping[11] = (left_sh_x, left_sh_y)
        mapping[12] = (right_sh_x, right_sh_y)

        proxy = LandmarksProxy(mapping, w, h, lm68=lm68)
        # return both face landmarks and a pose-like proxy (so necklace uses shoulder points)
        return proxy, proxy, img_for_use