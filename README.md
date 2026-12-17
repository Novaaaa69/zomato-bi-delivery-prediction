# Zomato Business Intelligence & Delivery Time Prediction Platform

## GitHub Repository

https://github.com/Novaaaa69/zomato-bi-delivery-prediction

An end-to-end analytics and machine learning project covering database design,
SQL analysis, Python data processing, exploratory analysis, predictive modeling,
and executive reporting.

> **Status & Scope:** This repository is an **analytics prototype, not a validated ETA or churn system**. In `reports/pipeline_summary.json`, the operational delivery candidate has `production_readiness.status = "not_ready"` (XGBoost holdout RMSE `20.44` min vs. mean baseline `20.40` min), and the churn model has `ROC-AUC = 0.536`. Do not use either model for live ETA quoting or customer retention targeting.

## Project Structure

```text
Zomato_Business_Intelligence_Project/
├── data/
│   ├── raw/
│   └── cleaned/
├── sql/
│   ├── schema.sql
│   └── business_queries.sql
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_delivery_time_model.ipynb
│   └── 05_churn_model.ipynb
├── src/
│   ├── ingest.py
│   ├── clean.py
│   ├── features.py
│   ├── model_delivery.py
│   └── model_churn.py
├── models/
├── reports/
├── powerbi/
├── images/
└── documentation/
```

## Datasets

The raw data contains 12 interconnected CSV datasets: cities, customers,
restaurants, menu, delivery partners, orders, order items, payments, promotions,
customer feedback, weather, and traffic.

## Workflow

1. Load and validate the raw datasets.
2. Clean and normalize the data.
3. Create the relational database and run business SQL queries.
4. Engineer features and perform EDA.
5. Train and compare delivery-time and customer-churn models.
6. Review the completed six-page Power BI dashboard in `powerbi/zomato_dashboard.pbix`.
7. Publish reports and stakeholder-ready findings.

## Architecture

The pipeline follows the following order:

`Raw CSVs -> ingestion/profile -> cleaning/orphan removal -> feature engineering
-> analytical base table -> EDA -> two model families -> reports/artifacts`

Primary source tables are kept in `data/cleaned/` and the order-level analytical
dataset is `data/cleaned/analytical_base.csv`.

## Installation

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Power BI Desktop is a Windows-only authoring application and is not required to
run the Python pipeline.

## Usage

Run the complete pipeline:

```bash
python main.py
```

The cleaned tables, 30 EDA charts, model exports, comparisons, and pipeline
summary will be refreshed automatically. The database DDL and business query
bank are in `sql/`.

## SQL Query Highlights

The SQL deliverable includes 20+ saved queries covering joins, CASE expressions,
scalar/correlated subqueries, CTEs, window functions, reusable views, date
functions, and weather/traffic joins.

## EDA Highlights

The pipeline produces 15 Matplotlib charts and 15 Seaborn visualizations. Key
outputs include revenue by city/cuisine, order peaks, delivery distributions,
traffic/rain impacts, membership behavior, and cancellation patterns.

## Machine Learning Summary

The delivery model compares Linear Regression, Decision Tree, Random Forest,
Gradient Boosting, and XGBoost with a held-out test set and training-only
cross-validation. The churn model compares Logistic Regression, Decision Tree,
Random Forest, and Gradient Boosting with class-aware training, confusion
matrix, ROC curve, and feature importance.

## Run the Complete Pipeline

```bash
pip install -r requirements.txt
python main.py
```

The pipeline creates cleaned CSVs, 30 EDA charts, model artifacts, prediction
exports, metrics, a data-quality summary, and a JSON pipeline summary.

## Key Outputs

- Cleaned data: `data/cleaned/`
- SQL: `sql/schema.sql` and `sql/business_queries.sql`
- Jupyter notebooks: `notebooks/`
- Python modules: `src/`
- Model artifacts: `models/`
- Charts: `images/`
- Reports and presentation: `reports/`

## Measured Results

- Churn: no useful signal was found. The all-churn baseline has F1
  approximately 0.939, while the best model ROC-AUC is approximately 0.536;
  do not use this model for customer targeting.
- Delivery: the model now includes both `Delivered` and `Delivered Late`
  orders with valid durations (10,942 examples). Durations are modeled in the
  target's stated minutes, consistent with the PRD, although the source has no
  separate unit dictionary. Nonpositive values (109 completed orders) and
  values above the configured 300-minute limit (35 completed orders) are
  excluded from training; `DeliveryTimeRawMinutes` preserves their source
  values. No upper-tail winsorization is applied. Forty-two completed orders
  above the descriptive 96-minute Q3+3*IQR fence are flagged but retained.
- Delivery inputs use a pre-outcome feature allowlist; final `OrderStatus`,
  realized weather, hour-aggregated traffic, and other post-outcome fields are
  not model inputs. Evaluation uses a chronological holdout and date-grouped,
  time-ordered cross-validation.
- On the 2,201-row chronological holdout beginning 2024-08-07 (actual range
  8.0 to 297.0 minutes), XGBoost predicts a narrow 33.87 to 46.23 minute band
  and achieves RMSE 20.44 minutes, MAE 12.40 minutes, and R2 -0.003. The
  training-mean baseline has RMSE 20.40 minutes, so the model does not beat
  the baseline. Even after excluding the 11 extreme holdout values above the
  96.0-minute training fence, the 2,190 typical rows still yield RMSE 14.82
  minutes (MAE 11.49, R2 -0.013) versus a mean baseline RMSE of 14.78 minutes,
  showing that poor accuracy is not solely caused by extreme outliers. The
  holdout was inspected during exploratory comparisons and is diagnostic, not an
  untouched final evaluation.
- A separate retrospective benchmark conditioned on final `OrderStatus` has
  RMSE 17.58 minutes, MAE 9.29 minutes, and R2 0.257. It is only valid after
  delivery and cannot be used for a pre-delivery ETA. Metrics and predictions
  are in `reports/delivery_retrospective_metrics.json` and
  `reports/delivery_retrospective_predictions.csv`.
- Neither delivery approach meets the PRD targets of R2 >= 0.75 and
  RMSE <= 6 minutes. Because the source data exhibits high unexplained target
  variance and synthetic/structural noise (96% city mismatches, 33.4%
  pre-registration orders, 5.1% hourly traffic match, and missing customer
  coordinates, prep, and dispatch timestamps), the dataset lacks the underlying
  signal required to reach the PRD thresholds through modeling changes alone.
  The operational candidate is marked not ready in
  `reports/pipeline_summary.json`. Reliable route distance, preparation-stage,
  dispatch, and time-aligned traffic data are needed, along with a new
  untouched future holdout, an API, input validation, and monitoring.
  `reports/delivery_predictions.csv` includes `OrderID` and order date to
  verify each actual/predicted pairing.
- Data integrity still needs source-owner review: 96% of orders have customer
  and restaurant cities that differ, 96% have restaurant and delivery-partner
  cities that differ, and 5,624 of 16,863 orders (33.4%) predate the customer's
  parsed registration date. Only about 5% of orders match an exact city/date/hour
  traffic observation. Missing traffic and rainfall are now kept as unknown
  rather than being represented as moderate traffic or no rain.
- These issues are not silently corrected. `analytical_base.csv` includes
  row-level city-match, pre-registration, and weather/traffic-observation flags,
  plus the absolute difference between `FoodCost` and summed order-item prices.
  It also retains `DeliveryTimeRawMinutes` and adds target-range and
  extreme-duration flags; target-derived flags are for audit, not model inputs.
  `reports/data_quality_summary.json` records aggregate counts; unknown flag
  values mean the source fields needed for comparison were missing.
- The mixed-date parser supports abbreviated month names. All non-null
  customer registration and delivery-partner joining dates in the raw files
  are preserved as parsed dates in the cleaned tables.

## Power BI

The completed six-page report is saved at
[`powerbi/zomato_dashboard.pbix`](powerbi/zomato_dashboard.pbix). The `powerbi/`
folder also contains the dashboard documentation, theme, and starter DAX
measures. Open the PBIX in Power BI Desktop to explore the report.

## Future Improvements

- Add geocoded customer coordinates and road-distance or route-time features.
- Integrate dispatch timestamps and restaurant preparation-stage timestamps.
- Add live traffic and weather feeds.
- Add scheduled retraining and data-quality monitoring.
- Publish the dashboard to a governed Power BI workspace.
- Collect a new untouched future evaluation window and meet agreed business
  error thresholds before enabling any live predictions.
- Implement and load-test an API, input validation, model/version logging,
  monitoring, alerting, and rollback before production deployment.

## License

MIT License - see [LICENSE](LICENSE).

