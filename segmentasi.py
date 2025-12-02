import os
import cv2
import numpy as np
import config
from config import TRAIN_DIR, VAL_DIR


# =======================================================
#   GRABCUT - Segmentasi Wajah
# =======================================================
def grabcut_face(img):
    if img is None:
        return None

    h, w = img.shape[:2]
    rect = (5, 5, w - 10, h - 10)  # Fokus ke wajah

    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)

    try:
        cv2.grabCut(img, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        mask_final = np.where((mask == 0) | (mask == 2), 0, 1).astype("uint8")
        return img * mask_final[:, :, None]   # Hilangkan background
    except:
        return img
        

# =======================================================
#   PROSES SELURUH FOLDER DATASET
# =======================================================
def process_folder(src, dst):
    os.makedirs(dst, exist_ok=True)

    for person in os.listdir(src):
        src_p = os.path.join(src, person)
        if not os.path.isdir(src_p):
            continue

        dst_p = os.path.join(dst, person)
        os.makedirs(dst_p, exist_ok=True)

        print(f"[CLASS] {person}")

        for file in os.listdir(src_p):
            path_in = os.path.join(src_p, file)
            if not os.path.isfile(path_in):
                continue

            img = cv2.imread(path_in)
            seg = grabcut_face(img)

            cv2.imwrite(os.path.join(dst_p, file), seg)
            print(f"[SAVE] {file}")


# =======================================================
#   MAIN
# =======================================================
def main():
    
    print("\n=== SEGMENTASI DATASET (GrabCut) ===")

    print("\n[TRAIN]")
    process_folder(config.TRqAIN_DIR, TRAIN_DIR)

    print("\n[VAL]")
    process_folder(config.VAL_DIR, VAL_DIR)

    print("\n[SUKSES] Dataset berhasil disegmentasi.")
    print(f"Hasil di: {config.DATASET_DIR}")


if __name__ == "__main__":
    main()
