import unittest

import pandas as pd

from src.model_delivery import (
    DELIVERY_FEATURES,
    POST_OUTCOME_FEATURES,
    _date_grouped_time_splits,
    _chronological_train_test_split,
    _delivery_features,
    _status_conditioned_predictions,
)


class DeliveryFeatureTests(unittest.TestCase):
    def test_feature_allowlist_excludes_post_outcome_fields(self):
        self.assertFalse(POST_OUTCOME_FEATURES.intersection(DELIVERY_FEATURES))
        frame = pd.DataFrame({feature: [0] for feature in DELIVERY_FEATURES})
        frame["OrderStatus"] = ["Delivered"]
        frame["DeliveryTimeMinutes"] = [42]

        selected = _delivery_features(frame)

        self.assertEqual(tuple(selected.columns), DELIVERY_FEATURES)
        self.assertNotIn("OrderStatus", selected.columns)
        self.assertNotIn("DeliveryTimeMinutes", selected.columns)

    def test_chronological_split_keeps_dates_disjoint(self):
        frame = pd.DataFrame({
            "OrderDate": pd.date_range("2024-01-01", periods=10).repeat(2),
            "OrderTime": ["12:00:00", "13:00:00"] * 10,
            "OrderID": range(20),
        })

        train, test, test_start = _chronological_train_test_split(frame, 0.2)

        self.assertLess(train["OrderDate"].max(), test_start)
        self.assertGreaterEqual(test["OrderDate"].min(), test_start)
        self.assertTrue(set(train["OrderDate"]).isdisjoint(set(test["OrderDate"])))
        self.assertEqual(len(train) + len(test), len(frame))

    def test_time_validation_folds_keep_each_date_together(self):
        frame = pd.DataFrame({
            "OrderDate": pd.date_range("2024-01-01", periods=12).repeat(2),
        })

        for train_positions, test_positions in _date_grouped_time_splits(frame):
            train_dates = frame.iloc[train_positions]["OrderDate"]
            test_dates = frame.iloc[test_positions]["OrderDate"]
            self.assertLess(train_dates.max(), test_dates.min())
            self.assertTrue(set(train_dates).isdisjoint(set(test_dates)))

    def test_chronological_split_rejects_missing_dates(self):
        frame = pd.DataFrame({
            "OrderDate": ["2024-01-01", None],
            "OrderTime": ["12:00:00", "13:00:00"],
            "OrderID": [1, 2],
        })

        with self.assertRaisesRegex(ValueError, "OrderDate"):
            _chronological_train_test_split(frame)

    def test_retrospective_baseline_uses_training_status_means_only(self):
        train = pd.DataFrame({
            "OrderStatus": ["Delivered", "Delivered", "Delivered Late"],
            "DeliveryTimeMinutes": [30, 40, 60],
        })
        test = pd.DataFrame({"OrderStatus": ["Delivered Late", "Unknown"]})

        predictions = _status_conditioned_predictions(train, test)

        self.assertEqual(predictions.tolist(), [60.0, 130 / 3])


if __name__ == "__main__":
    unittest.main()
