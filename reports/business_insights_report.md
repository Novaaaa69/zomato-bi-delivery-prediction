# Zomato Business Insights Report

## Executive Summary

The project built a cleaned analytical dataset, 30 exploratory charts, a delivery-time regression comparison, and a 60-day customer churn classifier.

## Data Quality Findings

The delivery training cohort now includes both `Delivered` and `Delivered Late`
orders with valid durations (10,942 examples). Durations are treated as minutes
based on the target column name and the PRD's stated metric units; no separate
source data dictionary was provided. The cleaning step preserves parsed source
values in `DeliveryTimeRawMinutes`, excludes nonpositive and >300-minute
durations from training, and no longer silently caps high durations.
There are 109 nonpositive and 35 >300-minute completed-order values. A
descriptive Q3+3*IQR fence of 96 minutes flags 42 extreme observations, which
remain in training and full-test evaluation. Missing weather and traffic
features remain unknown.

The source tables still have serious consistency problems that cannot be
repaired safely without authoritative values: customer and restaurant cities
differ on 96.0% of orders; restaurant and delivery-partner cities differ on
96.0%; and 33.6% of orders with a known registration date predate that date.
Only about 5% of orders match an exact city/date/hour traffic observation.
Confirm these fields and their definitions with the data owner before using
the dataset operationally.

The analytical base now preserves these records and adds per-order flags for
city agreement, orders predating registration, and matched weather/traffic
observations. It also includes the absolute difference between `FoodCost` and
summed order-item prices; this is a comparison value, not a confirmed error
until the source field definitions are verified. See
`data_quality_summary.json` for the generated aggregate counts.

## Delivery Time Findings

The target values and predictions are both in the target's stated minute scale.
Rows are split with aligned `OrderID`/target indexes, and each scikit-learn
pipeline fits its imputers, scaler, and encoder within each training fold.
The test set contains 2,189 rows, including 10 values above the 96-minute
extreme fence calculated from the training set. Full-test scores retain those
values; no outliers are clipped from training or test.

| Model | Training CV RMSE (min) | Test RMSE (min) | Test R2 |
|---|---:|---:|---:|
| Mean baseline | — | 19.59 | -0.000 |
| LinearRegression | 18.99 | 19.65 | -0.007 |
| DecisionTree | 20.43 | 20.87 | -0.135 |
| RandomForest | 19.26 | 19.85 | -0.028 |
| GradientBoosting | 19.25 | 19.65 | -0.007 |
| XGBoost | 18.94 | 19.60 | -0.002 |

XGBoost was selected by training CV, but its test RMSE (19.60) is slightly
worse than the mean baseline (19.59); it is not a useful predictor. On the
2,179 test rows at or below the training-derived extreme fence, RMSE was
15.29 versus 15.28 for the mean baseline. Log1p-target training and an
expanded time/weather/partner feature set were also tried; neither improved
the held-out result. These results miss the PRD targets of R2 >= 0.75 and
RMSE <= 6 minutes. The model should not be used operationally. Collect
verified route distance, preparation-stage, dispatch, and time-aligned
traffic data, then evaluate on a chronological holdout. Since the random test
split was inspected during exploratory feature and target-transform comparisons,
these scores are diagnostic rather than a final unbiased estimate.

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
