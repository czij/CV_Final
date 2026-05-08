import cv2

cap = cv2.VideoCapture(0)

ret, frame = cap.read()
if ret:
    print(frame.shape)
else:
    print("Cannot read camera")

cap.release()