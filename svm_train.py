import os
import cv2
import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import config
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, auc
)
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.metrics import f1_score
from ekstraksi_fitur import extract_hog

# ======================================================
# LOAD DATASET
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
# SUBPLOT 2x2 (CM, ROC, PR, BAR)
# ======================================================
def plot_subplots(cm, labels, y_true, y_proba, acc, prec, rec, auc_val):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Face Recognition SVM Evaluation", fontsize=16)

    # --- CONFUSION MATRIX ---
    sns.heatmap(
        cm, annot=True, cmap="Blues", fmt="d",
        xticklabels=labels, yticklabels=labels,
        ax=axes[0, 0]
    )
    axes[0, 0].set_title("Confusion Matrix")

    # --- ROC CURVE ---
    classes = np.arange(len(labels))
    y_bin = label_binarize(y_true, classes=classes)

    for i, name in enumerate(labels):
        if y_proba.shape[1] <= i: continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        roc_auc = auc(fpr, tpr)
        axes[0, 1].plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.2f})")

    axes[0, 1].plot([0,1],[0,1],"k--")
    axes[0, 1].set_title("ROC Curve")
    axes[0, 1].legend()

    # --- PRECISION–RECALL PROXY ---
    for i, name in enumerate(labels):
        if y_proba.shape[1] <= i: continue
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        axes[1, 0].plot(tpr, fpr, label=name)

    axes[1, 0].set_title("Precision–Recall Proxy")
    axes[1, 0].legend()

    # --- BAR CHART ---
    axes[1, 1].bar(
        ["Acc", "Prec", "Rec", "AUC"],
        [acc, prec, rec, auc_val],
        color=["#4CAF50", "#2196F3", "#FFC107", "#E91E63"]
    )
    axes[1, 1].set_ylim(0, 1)
    axes[1, 1].set_title("Performance Metrics")

    plt.tight_layout()
    plt.show()

# ======================================================
# TRAIN FUNCTION
# ======================================================

# ======================================================
# F1-SCORE SUBPLOT FUNCTION
# ======================================================
def plot_f1_score(f1):
    # Membuat figure baru untuk menampilkan F1-Score
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(['F1-Score'], [f1], color="#4CAF50")
    ax.set_ylim(0, 1)
    ax.set_title("F1-Score", fontsize=14)
    ax.set_ylabel("Score")
    plt.tight_layout()
    plt.show()

# ======================================================
# TRAIN FUNCTION
# ======================================================
def train_svm():
    print("[INFO] Loading dataset...")
    X_train, y_train, X_val, y_val = load_dataset()

    # --- LABEL ENCODER ---
    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_val_enc   = encoder.transform(y_val)

    labels = list(encoder.classes_)

    print("[INFO] Training SVM...")

    # Membuat pipeline yang mencakup scaler dan SVM dengan kernel RBF
    model = Pipeline([
        ("scaler", StandardScaler()),  # Langkah pertama: Normalisasi data
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True))  # SVM dengan kernel RBF
    ])

    # Melatih model dengan pipeline
    model.fit(X_train, y_train_enc)

    # Prediksi dan probabilitas
    preds = model.predict(X_val)
    probs = model.predict_proba(X_val)

    # --- FIX jika probs hanya 1 kolom ---
    if probs.shape[1] == 1:
        probs = np.hstack([1 - probs, probs])

    # --- METRICS ---
    acc  = accuracy_score(y_val_enc, preds)
    prec = precision_score(y_val_enc, preds, average="macro")
    rec  = recall_score(y_val_enc, preds, average="macro")
    f1   = f1_score(y_val_enc, preds, average="macro")  # Menambahkan F1-Score

    try:
        auc_val = roc_auc_score(y_val_enc, probs, multi_class="ovr", average="macro")
    except:
        auc_val = 0.0

    print("\n=== MODEL PERFORMANCE ===")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")  # Menampilkan F1-Score
    print(f"AUC       : {auc_val:.4f}")

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_val_enc, preds, target_names=labels))

    # --- CONFUSION MATRIX ---
    cm = confusion_matrix(y_val_enc, preds)

    # --- SUBPLOT 2×2 ---
    plot_subplots(cm, labels, y_val_enc, probs, acc, prec, rec, auc_val)

    # --- PLOT F1-SCORE ---
    plot_f1_score(f1)  # Menampilkan F1-Score di subplot terpisah

    # --- SAVE MODEL ---
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    joblib.dump((model, encoder), config.MODEL_PATH)

    print(f"[SAVED] Model disimpan → {config.MODEL_PATH}")
    return model, encoder
    print("[INFO] Loading dataset...")
    X_train, y_train, X_val, y_val = load_dataset()

    # --- LABEL ENCODER ---
    encoder = LabelEncoder()
    y_train_enc = encoder.fit_transform(y_train)
    y_val_enc   = encoder.transform(y_val)

    labels = list(encoder.classes_)

    print("[INFO] Training SVM...")

    # Membuat pipeline yang mencakup scaler dan SVM dengan kernel RBF
    model = Pipeline([
        ("scaler", StandardScaler()),  # Langkah pertama: Normalisasi data
        ("svm", SVC(kernel="rbf", C=10, gamma="scale", probability=True))  # SVM dengan kernel RBF
    ])

    # Melatih model dengan pipeline
    model.fit(X_train, y_train_enc)

    # Prediksi dan probabilitas
    preds = model.predict(X_val)
    probs = model.predict_proba(X_val)

    # --- FIX jika probs hanya 1 kolom ---
    if probs.shape[1] == 1:
        probs = np.hstack([1 - probs, probs])

    # --- METRICS ---
    acc  = accuracy_score(y_val_enc, preds)
    prec = precision_score(y_val_enc, preds, average="macro")
    rec  = recall_score(y_val_enc, preds, average="macro")
    f1   = f1_score(y_val_enc, preds, average="macro")  # Menambahkan F1-Score

    try:
        auc_val = roc_auc_score(y_val_enc, probs, multi_class="ovr", average="macro")
    except:
        auc_val = 0.0

    print("\n=== MODEL PERFORMANCE ===")
    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")  # Menampilkan F1-Score
    print(f"AUC       : {auc_val:.4f}")

    print("\n=== CLASSIFICATION REPORT ===")
    print(classification_report(y_val_enc, preds, target_names=labels))

    # --- CONFUSION MATRIX ---
    cm = confusion_matrix(y_val_enc, preds)

    # --- SUBPLOT 2×2 ---
    plot_subplots(cm, labels, y_val_enc, probs, acc, prec, rec, auc_val)

    # --- SAVE MODEL ---
    os.makedirs(config.MODEL_DIR, exist_ok=True)
    joblib.dump((model, encoder), config.MODEL_PATH)

    print(f"[SAVED] Model disimpan → {config.MODEL_PATH}")
    return model, encoder
