# Zomato Business Insights Report

## Executive Summary

The project built a cleaned analytical dataset, 30 exploratory charts, a delivery-time regression comparison, and a 60-day customer churn classifier.

## Data Quality Findings

The delivery training cohort now includes both `Delivered` and `Delivered Late`
orders with recorded durations, increasing it to 10,942 examples. Missing
weather and traffic features are retained as unknown rather than being
misrepresented as no rain or moderate traffic.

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

The best delivery candidate was **GradientBoosting**, selected using training
cross-validation RMSE rather than the held-out test set.

- Mean baseline: R2=-0.000, RMSE=15.56 minutes
- LinearRegression: R2=-0.009, RMSE=15.63 minutes
- DecisionTree: R2=-0.148, RMSE=16.67 minutes
- RandomForest: R2=-0.016, RMSE=15.69 minutes
- GradientBoosting: R2 approximately 0.000 after tuning, RMSE=15.56 minutes

The selected candidate is effectively identical to the mean baseline and
does not meet the PRD targets of R2 >= 0.75 and RMSE <= 6 minutes. The higher
RMSE than the previous run reflects the inclusion of late deliveries, which
were previously omitted. The model should not be used to predict operational
delivery times. Collect reliable route distance, preparation-stage, dispatch,
and time-aligned traffic data, then re-evaluate on a chronological holdout.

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
