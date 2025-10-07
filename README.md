# 🩺 Diabetes Progression Prediction using Decision Tree Regressor

> A machine learning project that predicts the **disease progression of diabetes patients** using the **Decision Tree Regressor**, optimized through **GridSearchCV** for hyperparameter tuning.

---

## 🚀 Overview

This project demonstrates how to predict diabetes disease progression based on ten baseline medical variables such as age, BMI, blood pressure, and serum measurements.  
Using the **Diabetes dataset** from `scikit-learn`, the model is trained and tuned to minimize prediction error while providing interpretable results through a Decision Tree visualization.

---

## 🧠 Objectives

- Load and explore the Diabetes dataset from `scikit-learn`
- Analyze feature correlations with a heatmap
- Build and train a **Decision Tree Regressor**
- Tune model hyperparameters using **GridSearchCV**
- Evaluate model performance with key regression metrics
- Visualize the optimized decision tree for interpretability

---

## 🧰 Tech Stack

| Category | Libraries Used |
|-----------|----------------|
| Core | Python 3.11 |
| Data Handling | `pandas`, `numpy` |
| Visualization | `matplotlib`, `seaborn` |
| Machine Learning | `scikit-learn` |

---

## 📊 Dataset Information

**Dataset:** Diabetes dataset (from `sklearn.datasets`)  
**Number of Instances:** 442  
**Features:** 10 numeric medical attributes  
**Target:** Disease progression (continuous values)

**Feature Variables:**
- `age`: Age in years  
- `sex`: Gender  
- `bmi`: Body Mass Index  
- `bp`: Average blood pressure  
- `s1` to `s6`: Various blood serum measurements  

---

## 🧩 Project Workflow

### 1️⃣ Load Dataset
### 2️⃣ Convert to DataFrame
### 3️⃣ Train-Test Split
### 4️⃣ Correlation Analysis
### 5️⃣ Model Training
### 6️⃣ Hyperparameter Tuning
Best Parameters:
```
grid_search.best_params_
# {'criterion': 'squared_error', 'max_depth': 4, 'max_features': 'sqrt', 'splitter': 'best'}
```
### 7️⃣ Model Evaluation
📈 Results:
```
R² Score: 0.3119
Mean Absolute Error: 52.39
Mean Squared Error: 4353.78
```

## 🌳 Decision Tree Visualization
```
from sklearn import tree
import matplotlib.pyplot as plt

selectmodel = DecisionTreeRegressor(
    criterion='friedman_mse',
    max_depth=4,
    max_features='log2',
    splitter='best'
)
selectmodel.fit(X_train, y_train)

plt.figure(figsize=(15,10))
tree.plot_tree(selectmodel, filled=True)
plt.show()
```
📘 Interpretation:
The decision tree visualization helps interpret how the model splits features to predict diabetes progression based on health indicators.

## 🧮 Key Insights

- BMI and blood pressure show higher correlation with the target variable.

- The Decision Tree Regressor achieved an R² score of ~0.31 — modest performance but useful for interpretability.

- GridSearchCV efficiently optimized model hyperparameters for better generalization.

- Visualization enables a clear understanding of model decision boundaries.

## ⚙️ How to Run

**1. Clone the Repository**
```
git clone <your-repo-link>
cd diabetes-prediction
```

**2. Install Dependencies**
```
pip install -r requirements.txt
```

**3. Run the Script**
```
python diabetes_regression.py
```
