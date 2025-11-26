import cv2
import joblib
import numpy as np
from skimage.feature import hog
from ekstraksi_fitur import extract_hog
from preprocess import sharpen


def load_model():
    try:
        model = joblib.load("models/model_wajah.pkl")
        return model
    except:
        return None

def predict(model, face):
    # Preprocess
    face = sharpen(face)

    feat = extract_hog(face)
    feat = feat.reshape(1, -1)
    prob = model.predict_proba(feat)[0]
    label = model.predict(feat)[0]
    conf = np.max(prob)

    # jika probabilistik rendah → unknown
    if conf < 0.55:
        return "Unknown", conf
    return label, conf
