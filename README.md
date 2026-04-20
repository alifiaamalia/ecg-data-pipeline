# ECG Data Pipeline & Hybrid LSTM–Random Forest for Arrhythmia Detection

## Overview

This project presents an end-to-end data pipeline for ECG signal processing and arrhythmia classification using a hybrid machine learning approach. The model combines Long Short-Term Memory (LSTM) for temporal feature extraction with Random Forest for robust classification.

The system is designed to address class imbalance in ECG data and improve predictive performance for early detection of cardiac arrhythmias.

---

## Objectives

* Develop a structured data pipeline for ECG signal processing
* Handle imbalanced datasets using oversampling techniques
* Extract temporal features using deep learning (LSTM)
* Improve classification performance using a hybrid model (LSTM + Random Forest)
* Evaluate model performance using standard metrics

---

## Model Architecture

**Hybrid Model Workflow:**

```
ECG Signal
   ↓
Preprocessing (Scaling & Cleaning)
   ↓
Random Oversampling
   ↓
LSTM Model (Feature Extraction)
   ↓
Feature Vector
   ↓
Random Forest Classifier
   ↓
Prediction Output
```

---

## Tech Stack

* **Programming**: Python
* **Data Processing**: Pandas, NumPy
* **Machine Learning**: Scikit-learn
* **Deep Learning**: TensorFlow / Keras
* **Imbalanced Data Handling**: Imbalanced-learn

---

## Project Structure

```
ecg-data-pipeline/
│
├── data/
│   ├── raw/              # Raw ECG dataset
│   └── processed/        # Processed data (optional)
│
├── src/
│   ├── preprocessing.py  # Data loading & scaling
│   ├── oversampling.py   # Handle class imbalance
│   ├── lstm_model.py     # LSTM architecture
│   └── hybrid_model.py   # Feature extraction + RF
│
├── pipeline/
│   └── train_pipeline.py # End-to-end pipeline
│
├── requirements.txt
└── README.md
```

---

## Data Pipeline

1. Load ECG dataset (MIT-BIH)
2. Preprocess data (normalization & splitting)
3. Handle class imbalance using Random Oversampling
4. Train LSTM model on time-series data
5. Extract latent features from LSTM
6. Train Random Forest on extracted features
7. Evaluate model performance

---

## Evaluation Metrics

* Accuracy
* Precision (Macro)
* Recall (Macro)
* F1-Score (Macro)
* Confusion Matrix

---

## How to Run

### 1. Clone repository

```bash
git clone https://github.com/alifiaamalia/ecg-data-pipeline.git
cd ecg-data-pipeline
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare dataset

Place dataset files inside:

```
data/raw/
```

Expected files:

* `mitbih_train.csv`
* `mitbih_test.csv`

---

### 4. Run pipeline

```bash
python pipeline/train_pipeline.py
```

---

## Dataset

* MIT-BIH Arrhythmia Dataset
* Not included in this repository due to size limitations

---

## Key Results (Example)

* Hybrid model improves performance compared to standalone LSTM
* Better handling of minority classes
* More stable predictions on imbalanced ECG data

---

## Key Highlights

* End-to-end data pipeline (production-style structure)
* Hybrid ML + DL approach
* Handles real-world imbalanced data problem
* Modular and scalable codebase

---

## Author

**Alifia Amalia Azzara**
Informatics Graduate | Data & Cloud Enthusiast

---

## Notes

This project was developed as part of a final thesis focusing on early detection of cardiac arrhythmia using ECG signals and hybrid machine learning models.
