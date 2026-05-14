import cv2
import numpy as np

def rotate_image(img, angle, method='nearest'):
    """Rotate image around its center.
    - method='nearest' uses fast nearest-neighbor sampling (vectorized) and is
      significantly faster for real-time overlays.
    - method='bilinear' uses bilinear interpolation (slower) for better quality.
    """
    h, w = img.shape[:2]
    # use negative angle so positive rotates counter-clockwise visually
    angle_rad = np.deg2rad(-angle)
    cos_a = np.cos(angle_rad); sin_a = np.sin(angle_rad)
    cx = (w - 1) / 2.0; cy = (h - 1) / 2.0
    # destination grid
    xv, yv = np.meshgrid(np.arange(w), np.arange(h))
    xr = xv - cx; yr = yv - cy
    src_x = cos_a * xr + sin_a * yr + cx
    src_y = -sin_a * xr + cos_a * yr + cy
    if method == 'nearest':
        xi = np.rint(src_x).astype(np.int32)
        yi = np.rint(src_y).astype(np.int32)
        np.clip(xi, 0, w - 1, out=xi); np.clip(yi, 0, h - 1, out=yi)
        if img.ndim == 3:
            return img[yi, xi]
        return img[yi, xi]
    # bilinear fallback
    x0 = np.floor(src_x).astype(np.int32); y0 = np.floor(src_y).astype(np.int32)
    x1 = x0 + 1; y1 = y0 + 1
    x0 = np.clip(x0, 0, w - 1); x1 = np.clip(x1, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1); y1 = np.clip(y1, 0, h - 1)
    wa = (x1 - src_x).reshape(h, w, 1); wb = (src_x - x0).reshape(h, w, 1)
    wc = (y1 - src_y).reshape(h, w, 1); wd = (src_y - y0).reshape(h, w, 1)
    if img.ndim == 3:
        Ia = img[y0, x0]; Ib = img[y0, x1]; Ic = img[y1, x0]; Id = img[y1, x1]
        out = wa * (wc * Ia + wd * Ic) + wb * (wc * Ib + wd * Id)
    else:
        Ia = img[y0, x0]; Ib = img[y0, x1]; Ic = img[y1, x0]; Id = img[y1, x1]
        out = wa[:, :, 0] * (wc[:, :, 0] * Ia + wd[:, :, 0] * Ic) + wb[:, :, 0] * (wc[:, :, 0] * Ib + wd[:, :, 0] * Id)
    out = np.clip(out, 0, 255).astype(img.dtype)
    return out

def smooth(prev, curr, alpha=0.6):
    if prev is None:
        return float(curr)
    return float(alpha * prev + (1 - alpha) * curr)