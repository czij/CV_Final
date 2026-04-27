import mediapipe as mp
import cv2

mp_face_mesh = mp.solutions.face_mesh
mp_pose = mp.solutions.pose

class FaceDetector:
    def __init__(self):
        self.face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1)
        self.pose = mp_pose.Pose()

    def get_landmarks(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        face_result = self.face_mesh.process(rgb)
        pose_result = self.pose.process(rgb)

        face = None
        pose = None

        if face_result.multi_face_landmarks:
            face = face_result.multi_face_landmarks[0]

        if pose_result.pose_landmarks:
            pose = pose_result.pose_landmarks

        return face, pose