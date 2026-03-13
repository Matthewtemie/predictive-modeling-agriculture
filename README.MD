# Predictive Modeling for Agriculture

## Project Overview

A machine learning project that helps a farmer select the best crop for their field based on soil measurements. Due to budget constraints, the farmer can only afford to measure **one** soil property — so the goal is to identify which single feature is the strongest predictor of crop type.

## Dataset

The dataset (`soil_measures.csv`) contains 2,200 soil samples across 22 crop types with the following columns:

| Column | Description |
|--------|-------------|
| `N` | Nitrogen content ratio in the soil |
| `P` | Phosphorous content ratio in the soil |
| `K` | Potassium content ratio in the soil |
| `ph` | pH value of the soil |
| `crop` | Optimal crop for that soil (target variable) |

## Approach

1. **Exploratory Data Analysis** — Checked for missing values and confirmed this is a multi-class classification problem (22 crop types).
2. **Train-Test Split** — Split the data 80/20 using `train_test_split`.
3. **Feature Evaluation** — Trained a separate Logistic Regression model for each feature individually and evaluated using the **weighted F1-score**.
4. **Best Feature Selection** — Identified the single most predictive feature based on F1-score.

## Key Result

**Potassium (K)** is the single best predictor of crop type. If the farmer can only afford one soil test, measuring potassium gives the best predictive performance.

## Technologies Used

- Python 3
- pandas
- scikit-learn (Logistic Regression, F1-score)

## How to Run

```bash
pip install pandas scikit-learn
python notebook.py
```