import os
import cv2
import joblib
import numpy as np
import config
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, auc
)
from skimage.feature import hog
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import seaborn as sns


# ======================================================
# 1. HOG Extractor
# ======================================================
def extract_hog(image):
    image = cv2.resize(image, (128,128))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return hog(
        gray,
        orientations=9,
        pixels_per_cell=(8,8),
        cells_per_block=(2,2),
        block_norm='L2-Hys'
    )


# ======================================================
# 2. Load Dataset
# ======================================================
def load_dataset():
    X_train, y_train = [], []
    X_val, y_val = [], []

    # TRAIN
    for person in os.listdir(config.TRAIN_DIR):
        pdir = os.path.join(config.TRAIN_DIR, person)
        if not os.path.isdir(pdir): continue

        for file in os.listdir(pdir):
            img = cv2.imread(os.path.join(pdir, file))
            feat = extract_hog(img)
            X_train.append(feat)
            y_train.append(person)

    # VAL
    for person in os.listdir(config.VAL_DIR):
        pdir = os.path.join(config.VAL_DIR, person)
        if not os.path.isdir(pdir): continue

        for file in os.listdir(pdir):
            img = cv2.imread(os.path.join(pdir, file))
            feat = extract_hog(img)
            X_val.append(feat)
            y_val.append(person)

    return np.array(X_train), np.array(y_train), np.array(X_val), np.array(y_val)


# ======================================================
# 3. Plot Confusion Matrix
# ======================================================
def plot_confusion_matrix(cm, labels):
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
                xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


# ======================================================
# 4. Plot Metrics Bar Chart
# ======================================================
def plot_bar_chart(acc, prec, rec, auc_val):
    plt.figure(figsize=(6,5))
    sns.barplot(x=["Acc","Prec","Rec","AUC"], y=[acc, prec, rec, auc_val])
    plt.ylim(0,1)
    plt.title("Model Performance Metrics")
    plt.show()


# ======================================================
# 5. Plot ROC (Auto Binary / Multi-Class)
# ======================================================
def plot_roc(y_true, y_proba, classes):
    n_classes = len(classes)

    # Binary ROC
    if n_classes == 2:
        plt.figure(figsize=(6,5))
        fpr, tpr, _ = roc_curve(y_true, y_proba[:,1])
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
        plt.plot([0,1], [0,1], "k--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("Binary ROC Curve")
        plt.legend()
        plt.show()
        return

    # Multi-Class ROC
    y_bin = label_binarize(y_true, classes=classes)

    plt.figure(figsize=(7,6))
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_bin[:,i], y_proba[:,i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{classes[i]} (AUC={roc_auc:.2f})")

    plt.plot([0,1],[0,1],'k--')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve (Multi-Class)")
    plt.legend()
    plt.show()


# ======================================================
# 6. Train SVM + Evaluate
# ======================================================
def train_svm():

    print("[INFO] Loading dataset...")
    X_train, y_train, X_val, y_val = load_dataset()

    print("[INFO] Training SVM...")
    model = SVC(kernel='linear', probability=True)
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    probs = model.predict_proba(X_val)

    # Fix: force 2-column proba if only 1 column
    if probs.shape[1] == 1:
        probs = np.hstack([1 - probs, probs])

    acc  = accuracy_score(y_val, preds)
    prec = precision_score(y_val, preds, average="macro")
    rec  = recall_score(y_val, preds, average="macro")

    try:
        auc_val = roc_auc_score(y_val, probs, multi_class="ovr", average="macro")
    except:
        auc_val = 0.0

    print("\n=== MODEL PERFORMANCE ===")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"AUC       : {auc_val:.4f}")

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_val, preds))

    cm = confusion_matrix(y_val, preds)
    print("\n=== CONFUSION MATRIX ===")
    print(cm)

    # Plot CM
    labels = sorted(list(set(y_val)))
    plot_confusion_matrix(cm, labels)

    # Plot ROC (auto binary/multi)
    plot_roc(y_val, probs, labels)

    # Bar chart
    plot_bar_chart(acc, prec, rec, auc_val)

    # Save model
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    print(f"[SAVED] Model disimpan → {config.MODEL_PATH}")

    return model
