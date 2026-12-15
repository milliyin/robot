import unittest

from ml.hagrid_augment import subject_stratified_sample


class HagridAugmentTest(unittest.TestCase):
    def test_subject_stratified_sample_caps_each_class(self):
        rows = []
        for label in ("one", "ok"):
            for subject in ("a", "b", "c"):
                for index in range(3):
                    rows.append(
                        {
                            "image_id": "{}-{}-{}".format(label, subject, index),
                            "source_label": label,
                            "user_id": subject,
                        }
                    )

        selected = subject_stratified_sample(rows, {"one", "ok"}, 5)

        self.assertEqual(len(selected), 10)
        self.assertEqual(sum(row["source_label"] == "one" for row in selected), 5)
        self.assertGreater(
            len({row["user_id"] for row in selected if row["source_label"] == "one"}),
            1,
        )


if __name__ == "__main__":
    unittest.main()
