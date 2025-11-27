import cv2, os, sys
import config
import time
from detectors import load_detector, detect_faces
from preprocess import sharpen
from svm_train import train_svm
from svm_predict import load_model, predict
from dataset_add import add_new_person
from matplotlib import pyplot as plt




def open_camera():
    max_retry = 10      # coba 10x
    retry = 0

    while retry < max_retry:
        if config.USE_IP_CAM:
            cap = cv2.VideoCapture(config.CAM_URL)
        else:
            cap = cv2.VideoCapture(config.CAM_INDEX)

        if cap.isOpened():
            print("[INFO] Kamera berhasil dibuka")
            return cap

        retry += 1
        print(f"[WARN] Kamera gagal dibuka. Coba lagi... ({retry}/{max_retry})")
        time.sleep(1)   # tunggu 1 detik sebelum mencoba lagi

    print("[ERROR] Tidak dapat membuka kamera setelah mencoba 10 kali")
    sys.exit()


def reset_camera(cap):
    cap.release()
    time.sleep(1)    
    new_cap = open_camera()
    print("Kamera Berhasil Direset")
    return new_cap

def crop_face(frame, box):
    x, y, w, h = box

    # shrink stabil: dagu aman, tidak terlalu zoom
    shrink_w = 0.06
    shrink_h = 0.02

    nx = int(x + w * shrink_w)
    ny = int(y + h * shrink_h)
    nw = int(w * (1 - 2 * shrink_w))
    nh = int(h * (1 - 2 * shrink_h))

    nx = max(0, nx)
    ny = max(0, ny)
    nw = max(1, nw)
    nh = max(1, nh)

    return frame[ny:ny+nh, nx:nx+nw], (nx, ny, nw, nh)

def main():
    detector = load_detector()
    model, encoder = load_model() 
    # Load model saat aplikasi mulai
    model_bundle = None
    if model is not None and encoder is not None:
        model_bundle = (model, encoder)


    cap = open_camera()

    print("[INFO] Face Recognition SVM Ready")
    print("[N] Tambah dataset")
    print("[R] Retrain model")
    print("[Q] Keluar")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Stream kamera bermasalah, mencoba reconnect")
            cap = reset_camera(cap)
            continue
        
        time.sleep(0.01)
        cv2.waitKey(23)

        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if config.UNMIRROR_VIEW:
            frame = cv2.flip(frame, 1)

        show = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = detect_faces(detector, gray)

        for (x, y, w, h) in faces:
            face_crop, (nx, ny, nw, nh) = crop_face(frame, (x, y, w, h))

            if model_bundle is not None:
                name, conf = predict(model_bundle, face_crop)
                label = f"{name} ({conf*100:.1f}%)"
            else:
                label = "Unknown"

            cv2.rectangle(show, (nx, ny), (nx+nw, ny+nh), (0,255,0), 2)
            cv2.putText(show, label, (nx, ny-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        cv2.imshow("Face Recognition SVM", show)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break

        elif key == ord('n'):
            name = input("Masukkan nama orang baru: ")
            add_new_person(cap, detector, name)

            print("[TRAIN] Training model...")
            model, encoder = train_svm()
            model_bundle = (model, encoder)
            print("[DONE] Training selesai.")
            
            cap = reset_camera(cap)

        elif key == ord('r'):
            print("[TRAIN] Retrain model...")
            model, encoder = train_svm()
            model_bundle = (model, encoder)
            print("[DONE] Retrain selesai.")
            
            cap = reset_camera(cap)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
