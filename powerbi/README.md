# Power BI Dashboard

The completed six-page Power BI report is saved as
[`zomato_dashboard.pbix`](zomato_dashboard.pbix). Open it in Power BI Desktop to
explore the report.

## Report Pages

1. Executive dashboard
2. Customer Analytics
3. Resturant Analysis
4. Delivery Anilyticals
5. Sales Dashboard
6. ML insight Page

The report includes overview, customer, restaurant, delivery, sales, and model
insight pages. The ML page visualizes the current model outputs; the evaluation
metrics and limitations are documented in the root README and `reports/`.
The PBIX page tabs still contain spelling inconsistencies in the restaurant and
delivery page names; correct them in Power BI Desktop if you continue editing.

## Source Tables

- `data/cleaned/analytical_base.csv`
- `data/cleaned/cities.csv`
- `data/cleaned/customers.csv`
- `data/cleaned/restaurants.csv`
- `data/cleaned/orders.csv`
- `data/cleaned/payments.csv`
- `data/cleaned/customer_feedback.csv`
- `data/cleaned/delivery_partners.csv`
- `reports/delivery_predictions.csv`
- `reports/churn_predictions.csv`

## Adding Measures

Open `starter_measures.dax` and add each measure individually in Power BI using
**Modeling > New measure**. Do not paste the whole file into one measure editor.
If Power BI reports a separator syntax error, replace argument commas with
semicolons according to the locale settings.

The delivery dataset has no promised-delivery-time column. The starter
`Late Delivery %` therefore uses delivered orders taking over 40 minutes as an
explicit proxy; change that threshold if the project defines a different SLA.
The `Active Customers` measure counts customers with an order in the latest
three months of the currently selected date range. Ensure `orders[OrderDate]`
is typed as Date in Power BI.
