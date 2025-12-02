import os

# ROOT Folder
ROOT_DIR = r"D:\Project smt5\face_recog_svm"

# Dataset
DATASET_DIR = os.path.join(ROOT_DIR, "dataset_segmented")
TRAIN_DIR   = os.path.join(DATASET_DIR, "train")
VAL_DIR     = os.path.join(DATASET_DIR, "val")

# Model
MODEL_DIR = os.path.join(ROOT_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "model_wajah.pkl")

# Haar Cascade
HAAR_PATH = os.path.join(ROOT_DIR, "haar", "haarcascade_frontalface_default.xml")

# Image size
IMG_SIZE = (128, 128)

# Camera
USE_IP_CAM = True
CAM_URL = "http://192.168.106.124:4747/video"
CAM_INDEX = 0
#CAM_URL = "http://192.168.0.128:4747/video"

# Misc
UNMIRROR_VIEW = True
BLUR_THRESH = 80.0

# Auto-create dirs
for d in [DATASET_DIR, TRAIN_DIR, VAL_DIR, MODEL_DIR]:
    os.makedirs(d, exist_ok=True)
