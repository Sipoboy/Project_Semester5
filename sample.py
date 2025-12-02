import config
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import hog
from skimage import exposure

# ===========================================================
# FIGURE 1 — IMAGE PROCESSING
# ===========================================================

# ===========================================================
# 1. SHARPEN
# ===========================================================
def sharpen(img):
    g = cv2.GaussianBlur(img, (3,3), 1.0)
    sharp = cv2.addWeighted(img, 1.5, g, -0.5, 0)
    return sharp

# ===========================================================
# 2. CHECK BLUR – Laplacian Variance
# ===========================================================
def check_blur(img_gray):
    fm = cv2.Laplacian(img_gray, cv2.CV_64F).var()
    return fm

# ===========================================================
# 3. GRABCUT SEGMENTATION
# ===========================================================
def grabcut_segment(img_rgb):
    h, w = img_rgb.shape[:2]
    rect = (10, 10, w-20, h-20)

    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1,65), np.float64)
    fgd = np.zeros((1,65), np.float64)

    cv2.grabCut(img_rgb, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)

    mask2 = np.where((mask==2)|(mask==0), 0, 1).astype("uint8")
    segmented = img_rgb * mask2[:,:,None]

    return segmented, mask2

# ===========================================================
# 4. LOAD GAMBAR
# ===========================================================
image = cv2.imread("Sample.jpg")        # Ganti nama file Anda
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# ===========================================================
# 5. DETEKSI WAJAH (Haar Cascade)
# ===========================================================
haar = cv2.CascadeClassifier(config.HAAR_PATH)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
faces = haar.detectMultiScale(gray, 1.2, 5)

if len(faces) == 0:
    raise Exception("Tidak ada wajah terdeteksi!")

x, y, w, h = faces[0]
face_det = image_rgb.copy()
cv2.rectangle(face_det, (x,y), (x+w,y+h), (0,255,0), 2)

# ===========================================================
# 6. CROP WAJAH
# ===========================================================
crop = image_rgb[y:y+h, x:x+w]

# ===========================================================
# 7. SHARPEN + RESIZE
# ===========================================================
crop_sharp = sharpen(cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
crop_sharp = cv2.cvtColor(crop_sharp, cv2.COLOR_BGR2RGB)
crop_resize = cv2.resize(crop_sharp, (128,128))

# ===========================================================
# 8. CHECK BLUR
# ===========================================================
gray_resize = cv2.cvtColor(crop_resize, cv2.COLOR_RGB2GRAY)
fm = check_blur(gray_resize)

# ===========================================================
# 9. NORMALISASI
# ===========================================================
norm = crop_resize.astype(np.float32) / 255.0

# Hasil akhir untuk segmentasi
final_output = crop_resize.copy()


# ===========================================================
# FIGURE 2 — SEGMENTASI (GRABCUT)
# ===========================================================
segmented, mask = grabcut_segment(final_output)


# ===========================================================
# FIGURE 3 — EKSTRAKSI FITUR HOG
# ===========================================================
seg_gray = cv2.cvtColor(segmented, cv2.COLOR_RGB2GRAY)

hog_feat, hog_img = hog(seg_gray, orientations=9,
                        pixels_per_cell=(8, 8),
                        cells_per_block=(2,2),
                        block_norm='L2-Hys',
                        visualize=True)

hog_img = exposure.rescale_intensity(hog_img, in_range=(0, 10))

plt.figure("IMAGE PROCESSING", figsize=(16,6))

plt.subplot(2,4,1);
plt.imshow(image_rgb); 
plt.title("Asli"); 
plt.axis("off")

plt.subplot(2,4,2); 
plt.imshow(face_det); 
plt.title("Deteksi Wajah (Haar)"); 
plt.axis("off")

plt.subplot(2,4,3); 
plt.imshow(crop); 
plt.title("Crop Wajah"); 
plt.axis("off")

plt.subplot(2,4,4); 
plt.imshow(crop_sharp); 
plt.title("Sharpen"); 
plt.axis("off")

plt.subplot(2,4,5); 
plt.imshow(crop_resize); 
plt.title("Resize 128×128"); 
plt.axis("off")

plt.subplot(2,4,6); 
plt.imshow(gray_resize, cmap="gray"); 
plt.title(f"Check Blur: {fm:.1f}"); 
plt.axis("off")

# print(norm)
plt.subplot(2,4,7); 
plt.imshow(norm); 
plt.title("Normalisasi (0–1)"); 
plt.axis("off")

plt.subplot(2,4,8); 
plt.imshow(final_output); 
plt.title("Hasil Akhir"); 
plt.axis("off")

plt.tight_layout()



plt.figure("SEGMENTASI", figsize=(14,4))

plt.subplot(1,3,1); 
plt.imshow(final_output); 
plt.title("Input Segmentasi"); 
plt.axis("off")

plt.subplot(1,3,2); 
plt.imshow(mask, cmap="gray"); 
plt.title("Mask GrabCut"); 
plt.axis("off")

plt.subplot(1,3,3); 
plt.imshow(segmented); 
plt.title("Segmentasi Akhir"); 
plt.axis("off")

plt.tight_layout()


plt.figure("EKSTRAKSI FITUR", figsize=(14,4))

plt.subplot(1,3,1); 
plt.imshow(segmented); 
plt.title("Input Segmentasi"); 
plt.axis("off")

plt.subplot(1,3,2); 
plt.imshow(seg_gray, cmap="gray"); 
plt.title("Gray"); 
plt.axis("off")

plt.subplot(1,3,3); 
plt.imshow(hog_img, cmap="gray"); 
plt.title("HOG Visualization"); 
plt.axis("off")

plt.tight_layout()
plt.show()
