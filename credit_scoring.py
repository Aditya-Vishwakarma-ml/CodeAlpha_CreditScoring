# CodeAlpha ML Internship - Task 1: Credit Scoring Model
# Dataset: German Credit Data (OpenML "credit-g"), needs internet once to download

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, classification_report)

# 1. load data
raw = fetch_openml("credit-g", version=1, as_frame=True)
df = raw.frame.copy()
print("Shape:", df.shape)
print(df["class"].value_counts())

# target: 1 = good credit, 0 = bad credit
y = (df["class"] == "good").astype(int)
X = df.drop(columns=["class"])

# 2. simple feature engineering
X["credit_per_month"] = X["credit_amount"] / X["duration"]
X["credit_to_age"] = X["credit_amount"] / X["age"]

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

prep = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

# 3. split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# 4. models
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
}

rows = []
fitted = {}
for name, clf in models.items():
    pipe = Pipeline([("prep", prep), ("clf", clf)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    prob = pipe.predict_proba(X_test)[:, 1]
    fitted[name] = (pipe, prob)
    rows.append({
        "Model": name,
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, prob),
    })

res = pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
print("\nModel comparison:")
print(res.round(4))

best = res.loc[0, "Model"]
print("\nBest model:", best)
print(classification_report(y_test, fitted[best][0].predict(X_test),
                            target_names=["bad", "good"]))

# 5. ROC curves
plt.figure(figsize=(6, 5))
for name, (_, prob) in fitted.items():
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, prob):.2f})")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Credit Scoring")
plt.legend()
plt.tight_layout()
plt.savefig("roc_curves.png")
plt.show()
