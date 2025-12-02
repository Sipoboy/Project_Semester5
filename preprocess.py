import cv2
import config

def sharpen(img):
    g = cv2.GaussianBlur(img, (3, 3), 1.0)
    return cv2.addWeighted(img, 1.5, g, -0.5, 0)

def is_blurry(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_64F).var()
    return lap < config.BLUR_THRESH, lap

def preprocess_face(face):
    face = sharpen(face)
    face = cv2.resize(face, config.IMG_SIZE)
    face = face.astype("float32") / 255.0
    return face


