# 📈 ML-04: Polynomial Regression and Regularization

This repository contains my machine learning project for **Sessions 4 and 5**. The primary goal of this project is to explore the problem of overfitting in Polynomial Regression when dealing with noisy data, and to implement regularization techniques (`Lasso` and `Ridge`) to build more generalized models.

## 📂 Project Structure

The project is divided into two main phases to demonstrate the evolution from manual testing to automated hyperparameter tuning:

### 1. The Baseline Model (Session 4)
**File:** `polynomial_baseline_v1.ipynb`
* **Data Generation:** Created a synthetic sinusoidal dataset with a 15% noise factor (`noise_factor = 0.15`) to simulate real-world data variance.
* **Data Splitting:** Applied a standard 75% training and 25% testing split.
* **Manual Iteration:** Used a basic `for` loop to manually test polynomial degrees ranging from 2 to 16.
* **Visualization:** Automatically generated and saved 14 comparative plots (Train vs. Test) into a local `plots` directory to visually inspect the impact of model complexity.

### 2. Smart Regression & Optimization (Session 5)
**File:** `smart_regression_v2.ipynb`
* **Automated Tuning:** Upgraded the manual baseline by implementing Scikit-Learn's `GridSearchCV` to automatically find the best hyperparameters.
* **Pipelines:** Encapsulated `PolynomialFeatures`, `StandardScaler`, and the Regression models (`Lasso` and `Ridge`) inside a `Pipeline` to prevent data leakage during cross-validation.
* **Optimal Selection:** The system intelligently searches for the best degree and `alpha` penalty, outputting a single, clean plot with the most optimal curves.

## 📊 Evaluation Metrics
To strictly compare model performance, the following metrics were calculated for both training and testing datasets:
- **MSE** (Mean Squared Error)
- **MAPE** (Mean Absolute Percentage Error)
- **R2 Score** (Coefficient of Determination)

## 🛠 Tech Stack
- Python
- Scikit-Learn (Pipelines, Linear Models, Model Selection)
- Pandas & NumPy
- Matplotlib (Data Visualization)