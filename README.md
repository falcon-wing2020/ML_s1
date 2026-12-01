# Customer Churn Prediction (Supervised Machine Learning)

Predicts which telecom customers are likely to leave, so a business can step in before they do.
This is a **binary classification** problem built on the Telco Customer Churn dataset (7,043 customers, 21 features).

## Results (held-out test set, 20% split)

| Metric    | Score |
|-----------|-------|
| ROC-AUC   | 0.841 |
| Recall    | 0.786 |
| Precision | 0.504 |
| F1-score  | 0.614 |
| Accuracy  | 0.738 |

The model is tuned for **recall**: it catches about 79% of customers who actually churn. In a retention
campaign, missing a churner usually costs more than contacting a customer who would have stayed.

## Approach

1. **Cleaning:** fixed blank `TotalCharges` values, encoded the target.
2. **Feature engineering:** `AvgMonthlySpend`, `NumServices`.
3. **Preprocessing:** standard scaling + one-hot encoding inside a scikit-learn `Pipeline` (no data leakage).
4. **Model comparison (5-fold CV, ROC-AUC):** Logistic Regression 0.846, XGBoost 0.842, Random Forest 0.826.
5. **Tuning:** `GridSearchCV` on the best model, with class weighting for the 26.5% churn imbalance.
6. **Evaluation:** confusion matrix, ROC curve, feature importance.

## Project structure

```
customer-churn-prediction/
├── churn_model.py          # full pipeline
├── data/Telco-Customer-Churn.csv
├── outputs/                # plots, saved model, results log
├── requirements.txt
└── README.md
```

## Run it

```bash
pip install -r requirements.txt
python churn_model.py
```

## Key takeaways

- Month-to-month contracts, fiber optic internet, short tenure and high monthly charges are the strongest churn signals.
- A simple, well-preprocessed Logistic Regression matched or beat tree models here, so a complex model is not always the better one.
- Accuracy alone is misleading with imbalanced classes; recall, precision and ROC-AUC tell the real story.

## Dataset

IBM Telco Customer Churn sample dataset.

## Next steps

Threshold tuning against a cost matrix, SHAP explanations, and a Streamlit app for live predictions.
