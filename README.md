# Medical Kit Usefulness Prediction

A machine learning solution developed for a hiring challenge to predict whether a medical kit is likely to be useful based on historical travel, sales, and product information. The project follows a modular pipeline covering data preprocessing, feature engineering, model training, evaluation, and prediction.

---

## Overview

The objective of this project is to build a binary classification model that predicts the usefulness of a medical kit using historical records containing travel duration, sales, commission, destination, product details, and other related features.

The solution emphasizes a structured machine learning workflow, from data preparation to model evaluation and submission generation.

---

## Problem Statement

Given historical information about medical kits, predict whether a kit will be useful.

This is formulated as a **binary classification** problem.

---

## Approach

The project follows a standard machine learning pipeline:

* Data loading
* Data preprocessing
* Feature engineering
* Model training
* Cross-validation
* Prediction generation

---

## Feature Engineering

Several preprocessing and feature engineering techniques were applied to improve model performance.

### Data Cleaning

* Clipped negative values for `Duration` and `Sales`
* Handled missing values
* Treated missing `Gender` values as a separate category

### Derived Features

* `Commission_Rate`
* `Sales_per_Duration`
* `Is_Short_Trip`
* `High_Sales`

### Encoding

Frequency encoding was applied to the following categorical features:

* Distributor
* Product
* Destination

---

## Model

**Algorithm**

* XGBoost Classifier

**Evaluation Metric**

* ROC-AUC

**Validation Strategy**

* Stratified K-Fold Cross-Validation (5 folds)

---

## Project Structure

```
project/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── gopal_gupta.ipynb
│
├── outputs/
│   └── submission.csv
│
├── scripts/
│   └── run_pipeline.py
│
├── src/
│   ├── data.py
│   ├── model.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
│
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```
git clone https://github.com/gopal092003/Medical-Kit-Usefulness-Prediction.git

cd Medical-Kit-Usefulness-Prediction
```

Create a virtual environment:

```
python -m venv venv
```

Activate the environment:

**Windows**

```
venv\Scripts\activate
```

**macOS / Linux**

```
source venv/bin/activate
```

Install the required packages:

```
pip install -r requirements.txt
```

---

## Dataset

Place the datasets in the following directory:

```
data/raw/
├── train.csv
└── test.csv
```

---

## Running the Pipeline

Execute the complete pipeline using:

```
python -m scripts.run_pipeline
```

---

## Output

The generated predictions are saved as:

```
outputs/submission.csv
```

---

## Results

* XGBoost was used as the primary classification model.
* Model performance was evaluated using ROC-AUC.
* Stratified K-Fold cross-validation was used to obtain a more reliable estimate of model performance.

---

## Notes

* Frequency encoding is computed independently for the training and test datasets, following the original competition notebook.
* The project focuses on building a strong baseline rather than extensive hyperparameter optimization.

---

## Future Improvements

* Leakage-safe encoding pipeline
* Hyperparameter optimization using Optuna
* Feature selection
* Model ensembling
* Experiment tracking with MLflow

---

## Author

**Gopal Gupta**

GitHub: https://github.com/gopal092003

---

## License

This project is intended for educational and evaluation purposes.
