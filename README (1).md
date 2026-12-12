# CodeAlpha_CreditScoring

Task 1 of the CodeAlpha Machine Learning Internship: predicting creditworthiness from financial history.

## What it does
Uses the German Credit dataset (OpenML) with details like credit amount, duration, age, savings and employment.
Two extra features are created (credit per month, credit to age ratio). Logistic Regression,
Decision Tree and Random Forest are trained and compared.

## Run
```
pip install numpy pandas matplotlib scikit-learn
python credit_scoring.py
```

## Metrics
Precision, Recall, F1-score, ROC-AUC and ROC curves.

## Tech
Python, scikit-learn, pandas, matplotlib
