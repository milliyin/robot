import unittest

from ml.collect_dataset import CSV_COLUMNS


class CombineHagridTrainingTest(unittest.TestCase):
    def test_collector_schema_retains_expected_columns(self):
        self.assertEqual(CSV_COLUMNS[:4], ["session_id", "label", "handedness", "timestamp"])
        self.assertEqual(len(CSV_COLUMNS), 67)


if __name__ == "__main__":
    unittest.main()
