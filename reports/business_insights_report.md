# Zomato Business Insights Report

## Executive Summary

The project built a cleaned analytical dataset, 30 exploratory charts, a delivery-time regression comparison, and a 60-day customer churn classifier.

## Delivery Time Findings

The best delivery candidate was **GradientBoosting**, selected using training
cross-validation RMSE rather than the held-out test set.

- Mean baseline: R2=-0.001, RMSE=10.42 minutes
- LinearRegression: R2=-0.007, RMSE=10.45 minutes
- DecisionTree: R2=-0.071, RMSE=10.78 minutes
- RandomForest: R2=-0.015, RMSE=10.49 minutes
- GradientBoosting: R2=-0.006 after tuning, RMSE=10.45 minutes

The selected candidate is slightly worse than the train-mean baseline on the
held-out set. It does not meet the PRD targets of R2 >= 0.75 and RMSE <= 6
minutes and should not be used to predict operational delivery times. The
current data lacks route distance, preparation-stage, and dispatch signals;
traffic coverage is also incomplete. Collect time-aligned operational data
and re-evaluate before deployment.

## Churn Findings

The evaluation cohort contains 8,401 customers who had ordered before the
60-day observation window; 88.5% had no order during that window. Customers
with no earlier order are excluded because they were not yet at risk of churn.

| Model | F1 | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|
| Always-churn baseline | 0.939 | 0.500 | 0.500 |
| LogisticRegression | 0.650 | 0.527 | 0.510 |
| DecisionTree | 0.652 | 0.536 | 0.536 |
| RandomForest | 0.854 | 0.507 | 0.487 |
| GradientBoosting | 0.939 | 0.505 | 0.514 |

The high F1 is explained by class imbalance: predicting churn for everyone
achieves F1=0.939. The best ROC-AUC is only 0.536, close to chance, so this
dataset does not support a useful churn predictor. Do not use these model
scores for retention targeting; collect stronger behavioral signals and
evaluate on later time periods before reconsidering deployment.

## Operational Recommendations

1. Standardize city names and 24-month order date definitions across teams.
2. Monitor weather, traffic, preparation, and dispatch factors before each delivery.
3. Do not target customers using the current churn model; validate a stronger
   model prospectively before testing retention interventions.
4. Review low-rated, high-cancellation restaurants using the composite score in SQL and Power BI.
5. Improve delivery target performance with distance and route-level features.
