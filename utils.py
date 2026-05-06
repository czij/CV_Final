import cv2
import numpy as np

def rotate_image(img, angle):
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))

def smooth(prev, curr, alpha=0.85):
    if prev is None:
        return float(curr)
    return float(alpha * prev + (1 - alpha) * curr)