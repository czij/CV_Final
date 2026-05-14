#!/usr/bin/env python3
"""
Simple CLI to remove white background from an uploaded accessory image and save
it into the project's `assets/<classname>/` folder as a PNG with alpha.

Usage examples:
  python3 tools/prepare_asset.py --input myhat.jpg --class hat --name 6 --crop
  python3 tools/prepare_asset.py -i upload.png -c glasses

The algorithm is intentionally simple and fast:
- Convert to HSV
- Consider pixels with high V (bright) and low S (low saturation) as background
- Morphological opening/closing to clean mask
- Optionally crop to object bounding box with padding
- Save RGBA PNG to assets/<class>/<name>.png

This tool is intended as a quick CLI helper; it is not a production-grade
matting/trimap solution but works well for clear white-background product shots.
"""

import argparse
import os
import time
import cv2
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ASSETS_DIR = os.path.join(ROOT, 'assets')


def remove_white_background_bgr(img, v_thresh=200, s_thresh=60, blur_ksize=5):
    """Return RGBA image where near-white background is made transparent.
    img: BGR uint8 image
    v_thresh: value threshold (0-255) for brightness to be considered white
    s_thresh: saturation threshold (0-255) to be considered low-saturation
    blur_ksize: kernel for median blur applied to mask (odd)
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # background mask: bright and unsaturated
    bg_mask = (v >= v_thresh) & (s <= s_thresh)
    mask = (~bg_mask).astype(np.uint8) * 255

    # clean mask: small morphological ops
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    # soften edges slightly
    if blur_ksize and blur_ksize > 1:
        if blur_ksize % 2 == 0:
            blur_ksize += 1
        mask = cv2.GaussianBlur(mask, (blur_ksize, blur_ksize), 0)

    # convert to 3-channel BGR + alpha
    b, g, r = cv2.split(img)
    alpha = mask
    rgba = cv2.merge([b, g, r, alpha])
    return rgba, mask


def save_output(rgba, out_path, crop_mask=None, crop_padding=8):
    # optionally crop to non-zero alpha region to reduce size
    if crop_mask is not None:
        ys, xs = np.where(crop_mask > 0)
        if len(xs) and len(ys):
            x0 = max(0, xs.min() - crop_padding);
            x1 = min(rgba.shape[1], xs.max() + crop_padding + 1)
            y0 = max(0, ys.min() - crop_padding);
            y1 = min(rgba.shape[0], ys.max() + crop_padding + 1)
            rgba = rgba[y0:y1, x0:x1]
    # ensure directory exists
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    cv2.imwrite(out_path, rgba)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', '-i', required=True, help='Input image path')
    p.add_argument('--class', '-c', dest='classname', required=True, choices=['hat','glasses','earring','necklace','shirt'], help='Accessory class (subfolder in assets)')
    p.add_argument('--name', '-n', help='Output name (filename without ext). If omitted uses timestamp')
    p.add_argument('--v-thresh', type=int, default=200, help='Value threshold for white background (0-255)')
    p.add_argument('--s-thresh', type=int, default=60, help='Saturation threshold for white background (0-255)')
    p.add_argument('--crop', action='store_true', help='Crop output to object bounding box')
    p.add_argument('--pad', type=int, default=8, help='Padding when cropping')
    args = p.parse_args()

    inp = os.path.abspath(args.input)
    if not os.path.exists(inp):
        raise SystemExit(f"Input not found: {inp}")

    img = cv2.imread(inp, cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit("Failed to read input image")

    rgba, mask = remove_white_background_bgr(img, v_thresh=args.v_thresh, s_thresh=args.s_thresh, blur_ksize=5)

    name = args.name if args.name else str(int(time.time()))
    out_dir = os.path.join(ASSETS_DIR, args.classname)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}.png")

    save_output(rgba, out_path, crop_mask=mask if args.crop else None, crop_padding=args.pad)

    print(f"Saved processed asset to: {out_path}")


if __name__ == '__main__':
    main()
