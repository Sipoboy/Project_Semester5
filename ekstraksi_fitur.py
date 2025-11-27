import cv2
import numpy as np
from skimage.feature import hog

def extract_hog(image):
    image = cv2.resize(image, (128,128))
    gray = cv2.cvtColor((image * 255).astype("uint8"), cv2.COLOR_BGR2GRAY)

    feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys" 
    )
    return feat  