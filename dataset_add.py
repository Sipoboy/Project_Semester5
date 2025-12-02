import cv2, os, time
import config
from preprocess import is_blurry, sharpen
from detectors import detect_faces
from segmentasi import grabcut_face

def crop_face(frame, box):
    x, y, w, h = box

    # shrink_w = 0.06
    # shrink_h = 0.02

    # nx = int(x + w * shrink_w)
    # ny = int(y + h * shrink_h)
    # nw = int(w * (1 - 2 * shrink_w))
    # nh = int(h * (1 - 2 * shrink_h))

    # nx = max(0, nx)
    # ny = max(0, ny)
    # nw = max(1, nw)
    # nh = max(1, nh)

    return frame[y:y+h, x:x+w], (x, y, w, h)

def add_new_person(cap, detector, name, total=100):
    save_train = os.path.join(config.TRAIN_DIR, name)
    save_val   = os.path.join(config.VAL_DIR, name)
    os.makedirs(save_train, exist_ok=True)
    os.makedirs(save_val, exist_ok=True)

    saved = 0
    last = 0

    print(f"[INFO] Mengambil dataset untuk {name}")

    while saved < total:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        if config.UNMIRROR_VIEW:
            frame = cv2.flip(frame, 1)

        show = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(detector, gray)

        if len(faces) > 0:
            face, (nx, ny, nw, nh) = crop_face(frame, faces[0])

            face = sharpen(face)
            blur, blur_val = is_blurry(face)
            face = grabcut_face(face)

            cv2.rectangle(show, (nx, ny), (nx+nw, ny+nh), (0,255,0), 2)
            cv2.putText(show, f"{saved}/{total} blur={blur_val:.1f}",
                        (nx, ny-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

            if not blur and time.time() - last > 0.22:
                filename = f"{saved:04d}.png"
                target = save_train if saved % 10 < 8 else save_val
                cv2.imwrite(os.path.join(target, filename), face)

                print(f"[SAVE] {filename} ({saved+1}/{total}) blur={blur_val:.1f}")
                saved += 1
                last = time.time()

        cv2.putText(show,
                    "[ESC] Keluar  |  Auto-capture  |  Lihat progress",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        cv2.imshow("Add Dataset", show)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    print("[INFO] Dataset selesai.")
    cv2.destroyWindow("Add Dataset")
