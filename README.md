# 🌍 Soil Type Classification Using K-Nearest Neighbors (KNN)

A beginner-friendly machine learning mini project that classifies soil images into **7 categories** using the **K-Nearest Neighbors (KNN)** algorithm. Built with Python and scikit-learn — suitable for college mini projects, semester-end ML submissions, and GitHub portfolios.

---

## 📌 Problem Statement

Given an image of soil, classify it into one of seven soil types using the KNN algorithm on flattened image feature vectors.

> **Note:** This is an **image classification** project using classical machine learning (KNN on flattened pixel features), **not** a tabular/CSV-based project.

---

## 🎯 Objective

- Load soil images organized in class-wise folders
- Preprocess images (resize, flatten, normalize)
- Train a KNN classifier with multiple K values
- Select the best K based on test accuracy
- Evaluate the model with standard classification metrics
- Generate and save visualizations

---

## 📂 Dataset Description

**Source:** [Kaggle – Comprehensive Soil Classification Datasets by AI4A Lab](https://www.kaggle.com/)

The dataset contains soil images organized into sub-folders, where each folder name represents a soil class. Images are in `.jpg`, `.jpeg`, `.png`, and `.webp` formats.

### Soil Classes Used

| # | Soil Type |
|---|-----------|
| 1 | Alluvial Soil |
| 2 | Arid Soil |
| 3 | Black Soil |
| 4 | Laterite Soil |
| 5 | Mountain Soil |
| 6 | Red Soil |
| 7 | Yellow Soil |

---

## 🤔 Why KNN?

KNN is a simple, intuitive, and easy-to-explain algorithm — making it ideal for beginner ML projects.

- **No training phase** — KNN is a lazy learner that memorizes the training data.
- **Easy to understand** — classifies based on the majority vote of the K nearest neighbors.
- **Works on numeric feature vectors** — we flatten images into 1-D vectors and use Euclidean distance.
- **Good baseline** — provides a starting point before trying more complex models.

---

## 🔄 Project Workflow

```
Load Images from Class Folders
        ↓
Resize All Images to 64×64 pixels
        ↓
Convert to RGB (3 channels)
        ↓
Flatten to 1-D Vector (12,288 features)
        ↓
Normalize Pixel Values to [0, 1]
        ↓
Encode Class Labels (LabelEncoder)
        ↓
Split into Train (80%) / Test (20%)
        ↓
Train KNN for K = 1 to 15
        ↓
Select Best K (highest accuracy)
        ↓
Evaluate Final Model
        ↓
Generate Visualizations & Save
```

---

## 📁 Folder Structure

```
Soil_Type_Classification_KNN/
├── dataset/
│   └── soil_images/
│       ├── Alluvial_Soil/
│       ├── Arid_Soil/
│       ├── Black_Soil/
│       ├── Laterite_Soil/
│       ├── Mountain_Soil/
│       ├── Red_Soil/
│       └── Yellow_Soil/
├── outputs/
│   ├── class_distribution.png
│   ├── knn_accuracy_vs_k.png
│   ├── confusion_matrix.png
│   └── sample_predictions.png
├── run_pipeline.py
├── workspace_setup.ipynb
├── requirements.txt
├── README.md
└── QUICKSTART.md
```

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| Python 3.x | Programming Language |
| NumPy | Numerical operations |
| Pandas | Data handling |
| Matplotlib | Plotting & visualization |
| Seaborn | Heatmaps & styled plots |
| scikit-learn | KNN classifier & metrics |
| Pillow (PIL) | Image loading & resizing |
| Jupyter Notebook | Interactive development |

---

## ⚙️ Installation Steps

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/Soil_Type_Classification_KNN.git
   cd Soil_Type_Classification_KNN
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Place the dataset**
   - Download the soil image dataset from Kaggle.
   - Copy the class folders into `dataset/soil_images/`.
   - Each sub-folder should contain images of that soil type.

---

## 🚀 How to Run

### Option 1: Run the Python Script
```bash
python run_pipeline.py
```
This runs the full pipeline end-to-end and saves all output plots to the `outputs/` folder.

### Option 2: Use the Jupyter Notebook
```bash
jupyter notebook workspace_setup.ipynb
```
Run each cell step-by-step for an interactive walkthrough.

---

## 📊 Output Files

After running the pipeline, the following files are saved in the `outputs/` folder:

| File | Description |
|------|-------------|
| `class_distribution.png` | Bar chart showing number of images per soil class |
| `knn_accuracy_vs_k.png` | Line graph of K values (1–15) vs test accuracy |
| `confusion_matrix.png` | Heatmap of the confusion matrix |
| `sample_predictions.png` | Grid of test images with actual vs predicted labels |

---

## 📈 Evaluation Metrics

The final model is evaluated using:

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correct predictions / total predictions |
| **Precision (Weighted)** | Weighted average precision across all classes |
| **Recall (Weighted)** | Weighted average recall across all classes |
| **F1-Score (Weighted)** | Harmonic mean of precision and recall |
| **Classification Report** | Per-class precision, recall, and F1-score |
| **Confusion Matrix** | Detailed breakdown of predictions vs actual labels |

---

## 📋 Example Results

```
==================================================
        FINAL MODEL EVALUATION
==================================================
  Best K         : 3
  Accuracy       : 0.XXXX
  Precision (W)  : 0.XXXX
  Recall    (W)  : 0.XXXX
  F1-Score  (W)  : 0.XXXX
==================================================
```

> **Note:** Actual values depend on the dataset size and image quality.

---

## ⚠️ Limitations

- **Flattened pixel features** — KNN on raw flattened pixels does not capture spatial patterns, textures, or edges effectively.
- **High dimensionality** — Each image becomes a 12,288-dimensional vector, making KNN computationally expensive (slow predictions on large datasets).
- **No feature extraction** — No advanced features (HOG, SIFT, color histograms) are used.
- **No data augmentation** — The model does not address potential class imbalance.
- **Distance metric sensitivity** — Euclidean distance in high dimensions can be unreliable (curse of dimensionality).

---

## 🚀 Future Improvements

- **Dimensionality Reduction** — Apply PCA to reduce feature dimensions before KNN.
- **Feature Engineering** — Use Histogram of Oriented Gradients (HOG) or color histograms instead of raw pixels.
- **Convolutional Neural Networks (CNNs)** — Use deep learning frameworks like TensorFlow or PyTorch for significantly better image classification accuracy.
- **Data Augmentation** — Apply rotations, flips, and color jittering to increase training data and handle class imbalance.
- **Cross-Validation** — Use K-Fold cross-validation instead of a single train-test split for more robust evaluation.
- **Other Classifiers** — Compare KNN with SVM, Random Forest, or Logistic Regression.

---

## 📄 License

This project is for **educational purposes** — college mini project / semester-end ML submission.

---

## 🙏 Acknowledgements

- **Dataset:** [AI4A Lab – Comprehensive Soil Classification Datasets (Kaggle)](https://www.kaggle.com/)
- **Algorithm:** K-Nearest Neighbors from scikit-learn
- **Inspiration:** Classical ML approach to image classification

---

> **This is an image classification project using KNN on flattened image features.** For production-level soil classification, consider using CNNs with transfer learning.
