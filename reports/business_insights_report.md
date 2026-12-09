# Zomato Business Insights Report

## Executive Summary

The project built a cleaned analytical dataset, 30 exploratory charts, a delivery-time regression comparison, and a 60-day customer churn classifier.

## Delivery Time Findings

The best delivery model was the tuned **RandomForest**.

- LinearRegression: R2=-0.011, RMSE=10.66 minutes
- DecisionTree: R2=0.009, RMSE=10.55 minutes
- RandomForest: R2=0.303 after tuning, RMSE=8.85 minutes
- GradientBoosting: R2=0.042 after tuning, RMSE=10.38 minutes

The observed RMSE remains above the PRD target of 6 minutes and R2 remains below 0.75. This indicates weak predictive signal in the available source features and/or substantial random variation in the target. Further work should add distance, courier route, restaurant preparation, and real-time traffic feeds.

## Churn Findings

- LogisticRegression: F1=0.646, ROC-AUC=0.497
- DecisionTree: F1=0.462, ROC-AUC=0.508
- RandomForest: F1=0.820, ROC-AUC=0.514
- GradientBoosting: F1=0.939, ROC-AUC=0.500

The best churn model was **GradientBoosting**. It should be used as a prioritization aid, not as an automated retention decision, and thresholds should be reviewed with Marketing.

## Operational Recommendations

1. Standardize city names and 24-month order date definitions across teams.
2. Monitor weather, traffic, preparation, and dispatch factors before each delivery.
3. Use churn probabilities to segment retention campaigns and A/B test interventions.
4. Review low-rated, high-cancellation restaurants using the composite score in SQL and Power BI.
5. Improve delivery target performance with distance and route-level features.
