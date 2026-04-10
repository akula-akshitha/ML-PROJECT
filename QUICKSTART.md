# ⚡ Quick Start Guide

Get the Soil Type Classification project running in under 5 minutes.

---

## 1. Install Requirements

```bash
cd Soil_Type_Classification_KNN
pip install -r requirements.txt
```

This installs: numpy, pandas, matplotlib, seaborn, scikit-learn, pillow, opencv-python, and jupyter.

---

## 2. Place the Dataset

Copy the soil class folders into the `dataset/soil_images/` directory:

```
dataset/
└── soil_images/
    ├── Alluvial_Soil/
    │   ├── 1.jpg
    │   ├── 2.jpg
    │   └── ...
    ├── Arid_Soil/
    │   └── ...
    ├── Black_Soil/
    │   └── ...
    ├── Laterite_Soil/
    │   └── ...
    ├── Mountain_Soil/
    │   └── ...
    ├── Red_Soil/
    │   └── ...
    └── Yellow_Soil/
        └── ...
```

Each sub-folder should contain images (`.jpg`, `.jpeg`, `.png`, `.webp`) of that soil type.

> **Tip:** If using the Kaggle dataset, copy the folders from either `CyAUG-Dataset/` (augmented) or `Orignal-Dataset/` (original).

---

## 3. Run the Pipeline Script

```bash
python run_pipeline.py
```

This will:
- Load all images from the class folders
- Preprocess images (resize to 64×64, flatten, normalize)
- Train KNN for K = 1 to 15
- Select the best K
- Print evaluation metrics (accuracy, precision, recall, F1-score)
- Save 4 visualization plots to the `outputs/` folder

---

## 4. Or Use the Jupyter Notebook

```bash
jupyter notebook workspace_setup.ipynb
```

Run each cell from top to bottom for a step-by-step interactive walkthrough.

---

## 5. Check the Outputs

After running, check the `outputs/` folder for:

| File | What It Shows |
|------|---------------|
| `class_distribution.png` | Number of images per soil class |
| `knn_accuracy_vs_k.png` | Accuracy for K = 1 to 15 |
| `confusion_matrix.png` | Confusion matrix heatmap |
| `sample_predictions.png` | Test images with actual vs predicted labels |

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `[ERROR] Dataset path does not exist` | Make sure `dataset/soil_images/` contains the class folders |
| `[ERROR] No class folders found` | Each soil type needs its own sub-folder inside `soil_images/` |
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| Notebook kernel not found | Run `pip install jupyter` and restart |

---

**That's it — you're ready to go! 🎉**
