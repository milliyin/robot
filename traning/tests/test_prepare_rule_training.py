import unittest

from ml.prepare_rule_training import TRAINING_SESSIONS


class PrepareRuleTrainingTest(unittest.TestCase):
    def test_viewed_sessions_are_not_training_sessions(self):
        self.assertEqual(TRAINING_SESSIONS, {1, 2, 6, 7})
        self.assertNotIn(3, TRAINING_SESSIONS)
        self.assertNotIn(4, TRAINING_SESSIONS)


if __name__ == "__main__":
    unittest.main()
