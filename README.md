# 🏥 Medical Kit Usefulness Prediction

This project is a machine learning solution developed as part of a hiring challenge.
The goal is to predict whether a medical kit will be useful based on historical data.

---

## 🔗 Repository

GitHub: https://github.com/gopal092003/Medical-Kit-Usefulness-Prediction

---

## 📌 Problem Statement

Given data related to medical kits (such as duration, sales, commission, product, destination, etc.), the objective is to:

> Predict the **target variable** indicating whether a medical kit is useful.

This is formulated as a **binary classification problem**.

---

## ⚙️ Approach

The solution follows a structured ML pipeline:

1. **Data Loading**
2. **Preprocessing & Feature Engineering**
3. **Model Training**
4. **Cross-Validation**
5. **Prediction & Submission Generation**

---

## 🧠 Feature Engineering

Key transformations applied:

* Clipping negative values (`Duration`, `Sales`)
* Derived features:

  * `Commission_Rate`
  * `Sales_per_Duration`
  * `Is_Short_Trip`
  * `High_Sales`
* Missing value handling:

  * `Gender` filled with a separate category
* Frequency Encoding:

  * `Distributor`
  * `Product`
  * `Destination`

---

## 🤖 Model

* **Algorithm:** XGBoost Classifier
* **Evaluation Metric:** ROC-AUC
* **Validation Strategy:** Stratified K-Fold (5 splits)

---

## 📁 Project Structure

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
├── src/
│   ├── data.py
│   ├── preprocess.py
│   ├── model.py
│   ├── train.py
│   └── predict.py
│
├── scripts/
│   └── run_pipeline.py
│
├── outputs/
│   └── submission.csv
│
├── requirements.txt
└── README.md
```

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/gopal092003/Medical-Kit-Usefulness-Prediction.git
cd Medical-Kit-Usefulness-Prediction
```

---

### 2. Create virtual environment

```bash
python -m venv venv
```

Activate:

**Windows**

```bash
venv\Scripts\activate
```

**Mac/Linux**

```bash
source venv/bin/activate
```

---

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Add data

Place your dataset in:

```
data/raw/train.csv
data/raw/test.csv
```

---

### 5. Run pipeline

```bash
python -m scripts.run_pipeline.py
```

---

## 📊 Output

* Final predictions will be saved in:

```
outputs/submission.csv
```

---

## 📈 Results

* Model evaluated using **ROC-AUC**
* Cross-validation ensures robust performance estimation

---

## ⚠️ Notes

* Frequency encoding is computed independently on train and test (as per original notebook logic)
* No heavy hyperparameter tuning was performed (baseline optimized solution)

---

## 🔮 Future Improvements

* Proper encoding pipeline to avoid leakage
* Hyperparameter tuning (Optuna / GridSearch)
* Feature selection
* Model ensembling
* Experiment tracking (MLflow)

---

## 👤 Author

**Gopal Gupta**
GitHub: https://github.com/gopal092003

---

## 📜 License

This project is for educational and evaluation purposes only.
