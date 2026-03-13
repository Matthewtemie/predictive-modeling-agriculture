# All required libraries are imported here for you.
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn import metrics

# STEP 1: Load the dataset and perform EDA
crops = pd.read_csv("soil_measures.csv")
crops.head()

# Check for missing values
crops.isnull().sum()

# Check crop types (binary or multi-class?)
crops["crop"].unique()

# STEP 2: Split the data
X = crops.drop(columns=["crop"])
y = crops["crop"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# STEP 3: Evaluate each feature's performance individually
feature_performance = {}

for feature in ["N", "P", "K", "ph"]:
    log_reg = LogisticRegression(max_iter=2000, random_state=42)
    log_reg.fit(X_train[[feature]], y_train)
    y_pred = log_reg.predict(X_test[[feature]])
    f1 = metrics.f1_score(y_test, y_pred, average="weighted")
    feature_performance[feature] = f1
    print(f"Feature: {feature}, F1-score: {f1:.4f}")

# STEP 4: Create the best_predictive_feature variable
best_feature = max(feature_performance, key=feature_performance.get)
best_predictive_feature = {best_feature: feature_performance[best_feature]}
print(best_predictive_feature)