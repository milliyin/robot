import unittest

from ml.make_label_review import exclusion_options, stratified_sample


class LabelReviewTest(unittest.TestCase):
    def test_stratifies_and_excludes_viewed_test_sessions(self) -> None:
        proposals = [
            {
                "session_id": "1",
                "current_label": "none",
                "proposed_label": "Open Palm",
                "csv_row": str(index),
            }
            for index in range(30)
        ]
        proposals.extend(
            {
                "session_id": "2",
                "current_label": "Fist",
                "proposed_label": "none",
                "csv_row": str(index + 100),
            }
            for index in range(3)
        )

        selected, populations = stratified_sample(proposals, 25)

        self.assertEqual(len(selected), 28)
        self.assertEqual(populations[(1, "none", "Open Palm")], 30)

    def test_none_to_fist_is_reported_as_optional_exclusion(self) -> None:
        options = exclusion_options(
            [
                {"current_label": "none", "proposed_label": "Fist"},
                {"current_label": "none", "proposed_label": "Open Palm"},
            ]
        )

        none_to_fist = next(
            option for option in options if option["option"] == "exclude_none_to_fist"
        )
        self.assertEqual(none_to_fist["rows"], 1)
        self.assertEqual(none_to_fist["default"], "off")


if __name__ == "__main__":
    unittest.main()
