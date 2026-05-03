# 🧠 CNN Fashion-MNIST Image Classifier

A deep learning project that builds and trains a **Convolutional Neural Network (CNN)** from scratch to classify clothing images using the **Fashion-MNIST** dataset. Implemented with TensorFlow & Keras.

---

## 📌 Project Overview

This project walks through the full machine learning pipeline — from data loading and preprocessing, to model training, evaluation, visualization, and saving. Three CNN architectures of increasing depth are compared to demonstrate the impact of model complexity on accuracy.

---

## 📦 Dataset — Fashion-MNIST

| Property | Value |
|----------|-------|
| Total Images | 70,000 |
| Training Set | 60,000 |
| Test Set | 10,000 |
| Image Size | 28 × 28 pixels (grayscale) |
| Classes | 10 |

**10 Clothing Classes:**

| Label | Class | Label | Class |
|-------|-------|-------|-------|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

The dataset is built into `tf.keras.datasets` and downloads automatically — no manual setup required.

---

## 🏗️ Model Architecture

A 3-block deep CNN followed by a fully connected classifier:

```
Input (28×28×1)
     ↓
Block 1 → Conv2D(32) → BatchNorm → Conv2D(32) → MaxPool → Dropout(0.25)
     ↓
Block 2 → Conv2D(64) → BatchNorm → Conv2D(64) → MaxPool → Dropout(0.25)
     ↓
Block 3 → Conv2D(128) → BatchNorm → MaxPool → Dropout(0.25)
     ↓
Flatten → Dense(256) → BatchNorm → Dropout(0.5)
     ↓
Dense(10, softmax)  ← Output: 10 classes
```

**Optimizer:** Adam (lr=0.001)  
**Loss:** Categorical Cross-Entropy  
**Metrics:** Accuracy, Precision, Recall

---

## ⚙️ Pipeline Steps

| Step | Description |
|------|-------------|
| 1 | Load Fashion-MNIST dataset |
| 2 | Exploratory Data Analysis (EDA) & class distribution |
| 3 | Preprocessing — normalization, reshape, one-hot encoding |
| 4 | Data augmentation — rotation, shift, flip, zoom |
| 5 | Build CNN model |
| 6 | Train with EarlyStopping & ReduceLROnPlateau callbacks |
| 7 | Plot learning curves (loss & accuracy) |
| 8 | Evaluate on test set |
| 9 | Confusion matrix & classification report |
| 10 | Visualize predictions |
| 11 | Compare Simple vs Medium vs Deep CNN |
| 12 | Visualize learned filters & feature maps |
| 13 | Save model in `.keras` and `.h5` formats |

---

## 🔄 Data Augmentation

To prevent overfitting and improve generalization, the following augmentations are applied during training:

- Random rotation up to 10°
- Horizontal and vertical shift up to 10%
- Random horizontal flip
- Random zoom up to 10%

---

## 📈 Training Callbacks

| Callback | Purpose |
|----------|---------|
| `EarlyStopping` | Stops training when `val_loss` stops improving (patience=5), restores best weights |
| `ReduceLROnPlateau` | Halves the learning rate when performance plateaus (patience=3, min_lr=1e-6) |

---

## 📊 Evaluation Metrics

The model is evaluated using:
- **Accuracy** — overall correct predictions
- **Precision** — how many predicted positives are actually positive
- **Recall** — how many actual positives were correctly identified
- **F1-Score** — harmonic mean of Precision and Recall
- **Confusion Matrix** — per-class breakdown of predictions
- **Classification Report** — per-class precision, recall, F1

---

## 🔬 Architecture Comparison

Three architectures are trained and compared:

| Architecture | Conv Layers | Description |
|-------------|-------------|-------------|
| Simple CNN | 1 | Single Conv layer + Dense |
| Medium CNN | 2 | Two Conv blocks + Dropout |
| Deep CNN (full model) | 3 | Three Conv blocks + BatchNorm + Dropout |

Comparison charts show both test accuracy and total parameter count across all three models.

---

## 🧩 Feature Map Visualization

The notebook includes:
- Visualization of all 32 learned filters in the first `Conv2D` layer
- Feature map outputs showing what each filter activates on for a real test image

This provides interpretability into what patterns the network has learned to detect.

---

## 💾 Saving & Loading the Model

The trained model is saved in two formats:

```
models/
├── fashion_cnn.keras     ← Recommended (modern Keras format)
└── fashion_cnn.h5        ← Legacy format (broader compatibility)
```

A loading and inference test is included to verify the saved model works correctly.

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.8+
- Jupyter Notebook or JupyterLab

### Install dependencies

```bash
pip install tensorflow opencv-python matplotlib scikit-learn seaborn pydot rich
```

### Run the notebook

```bash
jupyter notebook CNN_Fashion_Project_EN.ipynb
```

---

## 🗂️ Project Structure

```
├── CNN_Fashion_Project_EN.ipynb    # Main notebook
├── models/
│   ├── fashion_cnn.keras           # Saved model (Keras format)
│   └── fashion_cnn.h5              # Saved model (H5 format)
└── README.md
```

---

## 🔑 Key Concepts Demonstrated

- Convolutional layers and how filters extract spatial features
- The role of `BatchNormalization` in stabilizing training
- How `Dropout` reduces overfitting
- Why `MaxPooling` reduces spatial dimensions and computational cost
- The effect of network depth on model accuracy
- How to use callbacks to automate training decisions

---

## 🚀 Suggested Future Improvements

- Apply **Transfer Learning** using pretrained models (VGG16, ResNet50, MobileNetV2)
- Perform **Hyperparameter Tuning** (batch size, learning rate, filter counts)
- Add **Learning Rate Warmup** scheduling
- Extend to more complex datasets such as CIFAR-10 or ImageNet
- Deploy the model as a **web application** using Flask or FastAPI

---

## 🛠️ Tech Stack

![Python](https://img.shields.io/badge/Python-3.8+-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![Keras](https://img.shields.io/badge/Keras-Sequential-red)
![scikit-learn](https://img.shields.io/badge/scikit--learn-metrics-green)
![Matplotlib](https://img.shields.io/badge/Matplotlib-visualization-lightblue)
![Seaborn](https://img.shields.io/badge/Seaborn-visualization-teal)
