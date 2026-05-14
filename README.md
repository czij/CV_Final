# Virtual Try-On (OpenCV)

Overview

This is a real-time virtual try-on project for facial accessories (hat, glasses, earring, necklace) built with OpenCV and Python. It uses a DNN-based face detector and Facemark LBF for 68-point landmark estimation, and includes optional image enhancement to improve robustness under difficult lighting conditions.

Project structure (high level)

- `main.py`: entry point — camera capture, rendering order, and UI integration.
- `detector.py`: face detection, landmark extraction and image enhancement logic.
- `ui.py`: UI drawing, button interactions, and state persistence (`config.json`).
- `classes/`: accessory implementations (`hat.py`, `glasses.py`, `earring.py`, `necklace.py`).
- `overlay.py`: occlusion handling (face occlusion with accessories).
- `assets/`: accessory images and models (`assets/models/` should contain `deploy.prototxt`, `res10_300x300_ssd_iter_140000.caffemodel`, `lbfmodel.yaml`).

Quick start (recommended inside a virtual environment)

1. Create and activate a virtual environment (macOS / zsh):

   python3 -m venv .venv && source .venv/bin/activate

2. Install dependencies:

   python3 -m pip install --upgrade pip
   python3 -m pip install opencv-python opencv-contrib-python numpy

   Note: `opencv-contrib-python` is required for `cv2.face.createFacemarkLBF`.

3. Ensure the model files are in `assets/models/`:
   - `deploy.prototxt`
   - `res10_300x300_ssd_iter_140000.caffemodel`
   - `lbfmodel.yaml`

4. Run the application:

   python3 main.py

UI and keyboard shortcuts

- Mouse: the UI provides buttons to toggle accessories, switch styles, and adjust parameters.
- Keyboard shortcuts:
  - `e`: toggle image enhancement (ENH)
  - `l`: toggle landmark visualization (LM)
  - `m`: toggle max-strength enhancement visualization (MAX)
  - `g`: toggle grayscale enhanced visualization (GRAY)

Configuration

- `config.json`: UI state persistence (current styles, parameters, which items are shown, enhancement flags). Modify via UI or edit the file directly.

Sample collection

- The project contains a face sample collection utility that automatically saves cropped face areas to `dataset/` for later training or tuning. (If you need the specific keybindings or to re-enable the capture UI, I can restore them.)

Packaging into a standalone executable (PyInstaller)

1. Add a resource path helper to the code so the executable can locate bundled resources at runtime (recommended):

   ```python
   def resource_path(rel):
       import sys, os
       if getattr(sys, 'frozen', False):
           base = sys._MEIPASS
       else:
           base = os.path.abspath(os.path.dirname(__file__))
       return os.path.join(base, rel)
   ```

   Replace direct relative paths to `assets/` and `config.json` with `resource_path('assets/...')`.

2. Install PyInstaller:

   python3 -m pip install pyinstaller

3. Build a one-dir bundle for testing:

   pyinstaller --noconfirm --onedir --name VirtualTryOn --add-data "assets:assets" --add-data "config.json:." --hidden-import=cv2 --hidden-import=cv2.face main.py

4. Test the generated app at `dist/VirtualTryOn/VirtualTryOn` (or run within the `dist/VirtualTryOn` folder).

5. Create a single-file executable (onefile) once testing is successful:

   pyinstaller --noconfirm --onefile --name VirtualTryOn --add-data "assets:assets" --add-data "config.json:." --hidden-import=cv2 --hidden-import=cv2.face main.py

Notes and common issues

- If `cv2.face` is missing, install `opencv-contrib-python`.
- If the camera fails to open, try a different device index (e.g. `cv2.VideoCapture(1)`) or check macOS camera permissions.
- Large binary size is expected due to OpenCV and model files; include necessary data with `--add-data`.

What I can do next

- Add `resource_path` to the code and replace relative paths automatically.
- Run PyInstaller here and build a bundle (onedir or onefile).
- Create a macOS `.app` bundle or a detailed packaging script.

Tell me which of the above you'd like me to do and I'll proceed.

