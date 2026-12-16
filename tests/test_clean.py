import unittest

import pandas as pd

from src.clean import parse_mixed_date


class ParseMixedDateTests(unittest.TestCase):
    def test_parses_abbreviated_month_dates_without_losing_missing_values(self):
        values = pd.Series(["28 Feb 2024", "2024-02-29", None])

        parsed = parse_mixed_date(values)

        self.assertEqual(parsed.iloc[0], pd.Timestamp("2024-02-28"))
        self.assertEqual(parsed.iloc[1], pd.Timestamp("2024-02-29"))
        self.assertTrue(pd.isna(parsed.iloc[2]))


if __name__ == "__main__":
    unittest.main()
