import cv2
import joblib
import numpy as np
from skimage.feature import hog
import config
from ekstraksi_fitur import extract_hog
from preprocess import sharpen
from segmentasi import grabcut_face


def load_model():
    try:
        model, encoder = joblib.load(config.MODEL_PATH)
        print(f"[INFO] Model dan encoder loaded dari {config.MODEL_PATH}")
        return model, encoder
    except Exception as e:
        print(f"[ERROR] Gagal memuat model dan encoder: {e}")
        return None, None

def predict(model_bundle, face, thresh=0.55):
    model, encoder = model_bundle
    # Preprocess
    face = sharpen(face)
    
    face = grabcut_face(face)
    #ekstraksi fitur HOG
    feat = extract_hog(face).reshape(1, -1)
    #prediksi kelas encode dan probabilitas
    prob = model.predict_proba(feat)[0]
    label = model.predict(feat)[0]
    conf = float(prob[label])
    
    #ubah ke nama label asli
    name = encoder.inverse_transform([label])[0]
    

    # jika probabilistik rendah → unknown
    if conf < thresh:
        return "Unknown", conf
    return name, conf
