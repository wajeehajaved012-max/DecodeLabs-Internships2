# Startup Success Analysis & ML Prediction

A data analysis and machine learning project that explores patterns in startup outcomes using a dataset of 100,000 startups across 7 sectors.

---

## Dataset

The dataset is stored in `startup_success_dataset.csv` and contains 100,000 rows with no missing values. Each row represents a startup and includes 11 features: `funding_rounds`, `founder_experience_years`, `team_size`, `market_size_billion`, `product_traction_users`, `burn_rate_million`, `revenue_million`, `investor_type`, `sector`, `founder_background`, and `outcome`. The outcome column has three possible values — Failure, Acquisition, or IPO.

---

## Project Structure

```
├── startup_success_dataset.csv   # Raw dataset
├── analysis.py                   # Main analysis & ML script
└── README.md                     # Project documentation
```

---

## Setup & Installation

```bash
pip install pandas scikit-learn matplotlib
```

---

## Analysis Steps

### 1. Data Preprocessing

Numeric columns are cast to their correct types using `astype(int)` and `astype(float)`. Categorical columns such as `sector`, `investor_type`, and `founder_background` are label encoded using `LabelEncoder` from scikit-learn so they can be used as model inputs.

```python
df["revenue_million"] = df["revenue_million"].astype(float)
```

### 2. Exploratory Data Analysis

Basic statistics including mean, median, variance, and skewness are computed for all numeric columns. Value counts are used to explore the distribution of sectors, funding rounds, and outcomes. The top 10 startups by revenue are also identified.

### 3. Visualizations

Four plots are generated: a histogram showing the revenue distribution across all startups, a horizontal bar chart of the top 10 startups by revenue, a bar chart of average revenue grouped by funding stage, and a pie chart showing the breakdown of startup outcomes.

---

## ML Models

### Model 1 — Linear Regression (Predict Revenue)

The first model uses Linear Regression to predict `revenue_million` from three input features: `funding_rounds`, `founder_experience_years`, and `product_traction_users`. The dataset is split 80/20 for training and testing, and the model is evaluated using R² score and Mean Squared Error. Coefficients are printed to show how much each feature contributes to the prediction.

```python
from sklearn.linear_model import LinearRegression
model_lr = LinearRegression()
model_lr.fit(X_train, y_train)
```

To predict revenue for a new startup, pass in a DataFrame with the three input features and call `model_lr.predict()`.

### Model 2 — Decision Tree (Classify Success/Failure)

The second model uses a Decision Tree Classifier with a max depth of 3 to predict whether a startup will succeed (IPO or Acquisition) or fail. The target variable `success` is derived from the `outcome` column where 1 means success and 0 means failure. Input features are `funding_rounds`, `founder_experience_years`, and `revenue_million`. Model accuracy and feature importances are printed after training.

```python
from sklearn.tree import DecisionTreeClassifier
model_dt = DecisionTreeClassifier(max_depth=3, random_state=42)
model_dt.fit(X_train2, y_train2)
```

To classify a new startup, pass in a DataFrame with the three features and call `model_dt.predict()`. The output is 1 for success and 0 for failure.

---

## Key Findings

IPO startups averaged 3.0 funding rounds, 15.5 years of founder experience, $2.12M in revenue, and 548K users. In contrast, failed startups averaged only 1.7 funding rounds, 10.75 years of experience, $536K in revenue, and 226K users. Revenue (0.453) and product traction (0.418) are the strongest predictors of success, followed by funding rounds (0.237) and founder experience (0.199). Burn rate and market size have negligible correlation with outcome (under 0.005), and sector, investor type, and founder background show almost no difference in success rates across categories.

---

## Outcome Distribution

Out of 100,000 startups, 55,610 (55.6%) failed, 42,335 (42.3%) were acquired, and only 2,055 (2.1%) reached IPO. This class imbalance should be addressed when training classification models — consider using SMOTE or class weights for better model performance.

---

## Requirements

```
pandas
scikit-learn
matplotlib
```
