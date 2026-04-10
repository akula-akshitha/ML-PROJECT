"""
=============================================================
Soil Type Classification Using K-Nearest Neighbors (KNN)
=============================================================
This script classifies soil images into 7 categories using
the KNN algorithm on flattened image feature vectors.

Classes:
    - Alluvial Soil
    - Arid Soil
    - Black Soil
    - Laterite Soil
    - Mountain Soil
    - Red Soil
    - Yellow Soil

Author  : Student ML Project
Date    : 2026
=============================================================
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

# ----- Configuration -----
IMG_SIZE = 64                # Resize all images to 64x64 pixels
K_RANGE = range(1, 16)      # Try K values from 1 to 15
TEST_SIZE = 0.2              # 20% data for testing
RANDOM_STATE = 42            # For reproducibility

# Paths (relative to this script)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset", "soil_images")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Valid image extensions
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}


# =============================================================
# 1. Load Images from Class Folders
# =============================================================
def load_images_from_folders(dataset_path):
    """
    Read images from sub-folders inside the dataset directory.
    Each sub-folder name is treated as the class label.

    Returns:
        images (list)  : list of PIL Image objects
        labels (list)  : corresponding class label strings
        file_paths (list) : paths of loaded files (for debugging)
    """
    images = []
    labels = []
    file_paths = []

    if not os.path.exists(dataset_path):
        print(f"[ERROR] Dataset path does not exist: {dataset_path}")
        print("Please place soil image folders inside: dataset/soil_images/")
        return images, labels, file_paths

    class_folders = sorted([
        f for f in os.listdir(dataset_path)
        if os.path.isdir(os.path.join(dataset_path, f))
    ])

    if len(class_folders) == 0:
        print(f"[ERROR] No class folders found in: {dataset_path}")
        return images, labels, file_paths

    print(f"Found {len(class_folders)} class folders: {class_folders}\n")

    for class_name in class_folders:
        class_path = os.path.join(dataset_path, class_name)
        count = 0

        for filename in os.listdir(class_path):
            ext = os.path.splitext(filename)[1].lower()
            if ext not in VALID_EXTENSIONS:
                continue

            filepath = os.path.join(class_path, filename)
            try:
                img = Image.open(filepath)
                img = img.convert("RGB")  # Ensure 3-channel RGB
                images.append(img)
                labels.append(class_name)
                file_paths.append(filepath)
                count += 1
            except Exception as e:
                # Skip corrupt or unreadable images safely
                print(f"  [SKIP] Could not read: {filepath} — {e}")

        print(f"  Loaded {count} images from '{class_name}'")

    print(f"\nTotal images loaded: {len(images)}")
    return images, labels, file_paths


# =============================================================
# 2. Preprocess Images
# =============================================================
def preprocess_images(images, img_size=IMG_SIZE):
    """
    Resize each image to (img_size x img_size), convert to numpy
    array, flatten into a 1-D vector, and normalize pixel values.

    Why flatten?
        KNN works on numeric feature vectors, not 2-D images.
        Flattening converts a (64, 64, 3) image into a vector
        of length 64*64*3 = 12288.

    Returns:
        X (np.ndarray) : shape (n_samples, img_size*img_size*3)
    """
    feature_vectors = []

    for img in images:
        # Resize to fixed dimensions
        img_resized = img.resize((img_size, img_size))
        # Convert to numpy array
        img_array = np.array(img_resized, dtype=np.float64)
        # Flatten 3-D array (64,64,3) → 1-D vector (12288,)
        img_flat = img_array.flatten()
        # Normalize pixel values to [0, 1]
        img_flat = img_flat / 255.0
        feature_vectors.append(img_flat)

    X = np.array(feature_vectors)
    print(f"Feature matrix shape: {X.shape}")
    return X


# =============================================================
# 3. Encode Labels
# =============================================================
def encode_labels(labels):
    """
    Convert string class labels to integer codes using LabelEncoder.

    Returns:
        y (np.ndarray)    : encoded integer labels
        le (LabelEncoder) : fitted encoder (to decode later)
    """
    le = LabelEncoder()
    y = le.fit_transform(labels)
    print(f"Classes: {list(le.classes_)}")
    print(f"Encoded labels shape: {y.shape}")
    return y, le


# =============================================================
# 4. Train KNN with Multiple K Values
# =============================================================
def train_knn(X_train, y_train, X_test, y_test, k_range=K_RANGE):
    """
    Train KNN for each K in k_range and record test accuracy.

    Returns:
        k_accuracies (dict) : {k_value: accuracy}
        best_k (int)        : K with highest accuracy
    """
    k_accuracies = {}

    print("\n--- KNN Training (K = 1 to 15) ---")
    for k in k_range:
        knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
        knn.fit(X_train, y_train)
        y_pred = knn.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        k_accuracies[k] = acc
        print(f"  K = {k:2d}  |  Accuracy = {acc:.4f}")

    best_k = max(k_accuracies, key=k_accuracies.get)
    print(f"\n>>> Best K = {best_k} with Accuracy = {k_accuracies[best_k]:.4f}")
    return k_accuracies, best_k


# =============================================================
# 5. Evaluate Model
# =============================================================
def evaluate_model(X_train, y_train, X_test, y_test, best_k, label_encoder):
    """
    Train final KNN with the best K and print detailed metrics.

    Returns:
        model   : trained KNeighborsClassifier
        y_pred  : predictions on test set
    """
    model = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted")
    rec = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")

    print("\n" + "=" * 50)
    print("        FINAL MODEL EVALUATION")
    print("=" * 50)
    print(f"  Best K         : {best_k}")
    print(f"  Accuracy       : {acc:.4f}")
    print(f"  Precision (W)  : {prec:.4f}")
    print(f"  Recall    (W)  : {rec:.4f}")
    print(f"  F1-Score  (W)  : {f1:.4f}")
    print("=" * 50)

    class_names = list(label_encoder.classes_)
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=class_names))

    return model, y_pred


# =============================================================
# 6. Plot – Class Distribution
# =============================================================
def plot_class_distribution(labels, output_dir):
    """Bar chart showing number of images per soil class."""
    plt.figure(figsize=(10, 6))
    class_counts = pd.Series(labels).value_counts().sort_index()
    ax = class_counts.plot(kind="bar", color=sns.color_palette("Set2", len(class_counts)))
    ax.set_title("Class Distribution – Number of Images per Soil Type", fontsize=14)
    ax.set_xlabel("Soil Type", fontsize=12)
    ax.set_ylabel("Number of Images", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    # Add count labels on top of bars
    for i, v in enumerate(class_counts):
        ax.text(i, v + 2, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    save_path = os.path.join(output_dir, "class_distribution.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[SAVED] {save_path}")


# =============================================================
# 7. Plot – KNN Accuracy vs K
# =============================================================
def plot_accuracy_vs_k(k_accuracies, best_k, output_dir):
    """Line chart of K values vs test accuracy."""
    ks = list(k_accuracies.keys())
    accs = list(k_accuracies.values())

    plt.figure(figsize=(10, 6))
    plt.plot(ks, accs, marker="o", linewidth=2, color="#2196F3", label="Test Accuracy")
    plt.axvline(x=best_k, color="red", linestyle="--", label=f"Best K = {best_k}")
    plt.title("KNN Accuracy vs K Value", fontsize=14)
    plt.xlabel("K (Number of Neighbors)", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.xticks(ks)
    plt.ylim(0, 1.05)
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(output_dir, "knn_accuracy_vs_k.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[SAVED] {save_path}")


# =============================================================
# 8. Plot – Confusion Matrix
# =============================================================
def plot_confusion_matrix(y_test, y_pred, label_encoder, output_dir):
    """Heatmap of the confusion matrix."""
    cm = confusion_matrix(y_test, y_pred)
    class_names = list(label_encoder.classes_)

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title("Confusion Matrix – Soil Type Classification", fontsize=14)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("True Label", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    save_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"[SAVED] {save_path}")


# =============================================================
# 9. Plot – Sample Predictions
# =============================================================
def show_sample_predictions(X_test, y_test, y_pred, label_encoder, output_dir, n=8):
    """
    Display a grid of test images with their actual and predicted labels.
    """
    # Reconstruct images from flattened vectors
    img_size = IMG_SIZE
    n = min(n, len(X_test))
    indices = np.random.RandomState(RANDOM_STATE).choice(len(X_test), n, replace=False)

    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
    axes = axes.flatten()

    class_names = list(label_encoder.classes_)

    for i, idx in enumerate(indices):
        # Reshape flattened vector back to image
        img_array = X_test[idx].reshape(img_size, img_size, 3)
        actual = class_names[y_test[idx]]
        predicted = class_names[y_pred[idx]]
        color = "green" if actual == predicted else "red"

        axes[i].imshow(img_array)
        axes[i].set_title(f"Actual: {actual}\nPred: {predicted}", fontsize=9, color=color)
        axes[i].axis("off")

    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    plt.suptitle("Sample Predictions (Green = Correct, Red = Wrong)", fontsize=14, y=1.02)
    plt.tight_layout()
    save_path = os.path.join(output_dir, "sample_predictions.png")
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {save_path}")


# =============================================================
# MAIN PIPELINE
# =============================================================
def main():
    print("=" * 60)
    print("  Soil Type Classification Using KNN")
    print("=" * 60)

    # --- Ensure output directory exists ---
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --- Step 1: Load images ---
    print("\n[Step 1] Loading images from dataset folders...")
    images, labels, file_paths = load_images_from_folders(DATASET_DIR)

    if len(images) == 0:
        print("\nNo images found. Exiting.")
        return

    # --- Step 2: Visualize class distribution ---
    print("\n[Step 2] Plotting class distribution...")
    plot_class_distribution(labels, OUTPUT_DIR)

    # --- Step 3: Preprocess images ---
    print("\n[Step 3] Preprocessing images (resize, flatten, normalize)...")
    X = preprocess_images(images)

    # --- Step 4: Encode labels ---
    print("\n[Step 4] Encoding labels...")
    y, label_encoder = encode_labels(labels)

    # --- Step 5: Train-Test Split ---
    print("\n[Step 5] Splitting dataset into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"  Training samples : {X_train.shape[0]}")
    print(f"  Testing samples  : {X_test.shape[0]}")

    # --- Step 6: Train KNN with K = 1 to 15 ---
    print("\n[Step 6] Training KNN classifier...")
    k_accuracies, best_k = train_knn(X_train, y_train, X_test, y_test)

    # --- Step 7: Plot Accuracy vs K ---
    print("\n[Step 7] Plotting Accuracy vs K...")
    plot_accuracy_vs_k(k_accuracies, best_k, OUTPUT_DIR)

    # --- Step 8: Evaluate final model ---
    print("\n[Step 8] Evaluating final model with best K...")
    model, y_pred = evaluate_model(X_train, y_train, X_test, y_test, best_k, label_encoder)

    # --- Step 9: Confusion Matrix ---
    print("\n[Step 9] Plotting confusion matrix...")
    plot_confusion_matrix(y_test, y_pred, label_encoder, OUTPUT_DIR)

    # --- Step 10: Sample Predictions ---
    print("\n[Step 10] Plotting sample predictions...")
    show_sample_predictions(X_test, y_test, y_pred, label_encoder, OUTPUT_DIR)

    print("\n" + "=" * 60)
    print("  Pipeline Complete! Check the 'outputs/' folder.")
    print("=" * 60)


if __name__ == "__main__":
    main()
