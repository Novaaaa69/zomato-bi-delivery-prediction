# Power BI Dashboard Specification

Power BI Desktop is a Windows-first authoring tool and is not available in this
development environment. The cleaned star-schema-ready exports and model outputs
are provided for dashboard authoring.

## Required Pages

1. Executive Dashboard
2. Customer Analytics
3. Restaurant Analytics
4. Delivery Analytics
5. Sales Dashboard
6. ML Dashboard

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

## Core DAX Measures

```DAX
Total Revenue = SUM(orders[FinalAmount])
Total Orders = DISTINCTCOUNT(orders[OrderID])
Average Delivery Time = AVERAGE(orders[DeliveryTimeMinutes])
Late Delivery % =
    DIVIDE(
        CALCULATE(
            DISTINCTCOUNT(orders[OrderID]),
            orders[DeliveryTimeMinutes] > 40
        ),
        DISTINCTCOUNT(orders[OrderID])
    )
Active Customers =
    DISTINCTCOUNT(
        FILTER(orders, orders[OrderDate] >= EDATE(MAX(orders[OrderDate]), -3))
    )
Monthly Revenue =
    CALCULATE([Total Revenue], DATESMTD(orders[OrderDate]))
```
