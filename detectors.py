import cv2
import config

def load_detector():
    return cv2.CascadeClassifier(config.HAAR_PATH)

def detect_faces(detector, gray):
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(60, 60)
    )
    return faces
