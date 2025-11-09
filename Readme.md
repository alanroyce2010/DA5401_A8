# Ensemble Learning Models — Bike Sharing Demand Prediction
**Author:** Alan Royce Gabriel\
**Roll Number:** BS22B001 

This repository contains the implementation and analysis of various **ensemble regression techniques** to predict bike rental counts.  
The notebook explores how combining multiple models through **Bagging**, **Boosting**, and **Stacking** can significantly improve predictive performance over traditional baselines.

---

## Project Overview

The task involves predicting the **bike demand count (`cnt`)** based on temporal and environmental features such as season, weather, and time of day.  
A series of models are trained, tuned, and compared using **Root Mean Squared Error (RMSE)** as the performance metric.

---

## Models Implemented

### 🔹 Baseline Models
- **Decision Tree Regressor**
- **Linear Regression**

### 🔹 Ensemble Methods
1. **Bagging (Bootstrap Aggregating)** — reduces variance by averaging predictions from multiple trees trained on bootstrapped samples.  
2. **Boosting (Gradient Boosting Regressor)** — reduces bias by sequentially improving weak learners.  
3. **Stacking Regressor** — combines multiple base models (KNN, Bagging, Boosting) with a Ridge meta-learner to capture complementary strengths.

---

## Methodology

1. **Data Preprocessing**
   - Categorical features encoded using `OrdinalEncoder` or `OneHotEncoder`
   - Numerical features passed through unchanged
   - Train-test split with `train_test_split` (80–20 ratio)

2. **Model Training**
   - Pipelines built using `scikit-learn` to ensure consistent preprocessing
   - Hyperparameter tuning performed via `GridSearchCV`
   - Evaluation metric: **Root Mean Squared Error (RMSE)**

3. **Performance Comparison**
   All models are compared on both cross-validation and test RMSE.

---

## Results Summary

| Rank | Model                | Test RMSE |
|------|----------------------|-----------:|
| 1 | **Stacking Regressor** | **37.32** |
| 2 | Gradient Boosting     | 38.74 |
| 3 | Bagging Regressor     | 41.97 |
| 4 | Decision Tree          | 98.93 |
| 5 | Linear Regression      | 100.50 |

The **Stacking Regressor** achieved the lowest RMSE, outperforming all other models by effectively balancing the bias–variance trade-off and leveraging model diversity.

---

##  Insights

- **Bagging** improves stability by reducing variance.  
- **Boosting** focuses on iterative bias correction.  
- **Stacking** integrates multiple perspectives (local, stable, sequential) to achieve superior generalization.

---

## Stack

- **Language:** Python 3  
- **Libraries:**  
  - `scikit-learn` — modeling, pipelines, and hyperparameter tuning  
  - `numpy`, `pandas` — data manipulation  
  - `matplotlib`, `seaborn` — visualization  

---

