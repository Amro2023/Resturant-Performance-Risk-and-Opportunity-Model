import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from guestpulse import (
    GuestPulseDataError,
    build_guestpulse_dataset,
    build_recommendation,
    load_guestpulse_dataset,
)


class GuestPulseDatasetTests(unittest.TestCase):
    def profile_frame(self):
        return pd.DataFrame(
            [
                {
                    "business_id": "a",
                    "name": "High Risk Grill",
                    "city": "Austin",
                    "state": "TX",
                    "stars": 2.5,
                    "review_count": 120,
                    "low_rating_flag": 1,
                    "low_review_count_flag": 0,
                    "closed_flag": 0,
                    "basic_risk_score": 3,
                    "opportunity_flag": 0,
                    "is_fast_food": 1,
                },
                {
                    "business_id": "b",
                    "name": "Growth Cafe",
                    "city": "Denver",
                    "state": "CO",
                    "stars": 4.5,
                    "review_count": 60,
                    "low_rating_flag": 0,
                    "low_review_count_flag": 1,
                    "closed_flag": 0,
                    "basic_risk_score": 0,
                    "opportunity_flag": 1,
                    "is_coffee_tea": 1,
                },
                {
                    "business_id": "c",
                    "name": "Quiet Diner",
                    "city": "Boise",
                    "state": "ID",
                    "stars": 4.0,
                    "review_count": 8,
                    "low_rating_flag": 0,
                    "low_review_count_flag": 1,
                    "closed_flag": 0,
                    "basic_risk_score": 1,
                    "opportunity_flag": 0,
                },
            ]
        )

    def sentiment_frame(self):
        return pd.DataFrame(
            [
                {
                    "business_id": "a",
                    "sampled_review_count": 80,
                    "avg_review_stars": 2.7,
                    "negative_review_count": 36,
                    "neutral_review_count": 20,
                    "positive_review_count": 24,
                    "negative_review_percent": 0.45,
                    "neutral_review_percent": 0.25,
                    "positive_review_percent": 0.30,
                },
                {
                    "business_id": "b",
                    "sampled_review_count": 40,
                    "avg_review_stars": 4.6,
                    "negative_review_count": 3,
                    "neutral_review_count": 6,
                    "positive_review_count": 31,
                    "negative_review_percent": 0.075,
                    "neutral_review_percent": 0.15,
                    "positive_review_percent": 0.775,
                },
                {
                    "business_id": "c",
                    "sampled_review_count": 8,
                    "avg_review_stars": 4.0,
                    "negative_review_count": 1,
                    "neutral_review_count": 2,
                    "positive_review_count": 5,
                    "negative_review_percent": 0.125,
                    "neutral_review_percent": 0.25,
                    "positive_review_percent": 0.625,
                },
            ]
        )

    def test_join_coverage_and_classifications(self):
        result = build_guestpulse_dataset(self.profile_frame(), self.sentiment_frame())
        self.assertEqual(len(result.data), 3)
        self.assertEqual(result.join_coverage, 1.0)

        high_risk = result.data[result.data["business_id"] == "a"].iloc[0]
        growth = result.data[result.data["business_id"] == "b"].iloc[0]
        quiet = result.data[result.data["business_id"] == "c"].iloc[0]

        self.assertEqual(high_risk["guestpulse_risk_level"], "High risk")
        self.assertEqual(high_risk["marketing_readiness"], "Blocked until corrective action")
        self.assertEqual(growth["guestpulse_opportunity_level"], "Strong opportunity")
        self.assertEqual(growth["marketing_readiness"], "Ready for targeted growth")
        self.assertEqual(quiet["guestpulse_risk_level"], "Monitor")
        self.assertEqual(quiet["guestpulse_opportunity_level"], "Insufficient data")

    def test_recommendation_blocks_marketing_for_high_negative_sentiment(self):
        result = build_guestpulse_dataset(self.profile_frame(), self.sentiment_frame())
        high_risk = result.data[result.data["business_id"] == "a"].iloc[0]
        recommendation = build_recommendation(high_risk)
        self.assertEqual(recommendation["Priority"], "High")
        self.assertEqual(recommendation["Marketing-readiness gate"], "Blocked until corrective action")
        self.assertIn("Stabilize guest experience", recommendation["Business objective"])

    def test_recommendation_monitors_insufficient_data(self):
        result = build_guestpulse_dataset(self.profile_frame(), self.sentiment_frame())
        quiet = result.data[result.data["business_id"] == "c"].iloc[0]
        recommendation = build_recommendation(quiet)
        self.assertEqual(recommendation["Priority"], "Monitor")
        self.assertIn("too thin", recommendation["Operational diagnosis"])

    def test_missing_required_columns_raise_error(self):
        profile = self.profile_frame().drop(columns=["name"])
        with self.assertRaises(GuestPulseDataError):
            build_guestpulse_dataset(profile, self.sentiment_frame())

    def test_missing_file_raises_error(self):
        with TemporaryDirectory() as temp_dir:
            with self.assertRaises(GuestPulseDataError):
                load_guestpulse_dataset(Path(temp_dir) / "missing_profile.csv", Path(temp_dir) / "missing_sentiment.csv")

    def test_empty_profile_produces_empty_result(self):
        empty_profile = self.profile_frame().iloc[0:0]
        result = build_guestpulse_dataset(empty_profile, self.sentiment_frame())
        self.assertEqual(len(result.data), 0)
        self.assertEqual(result.join_coverage, 0.0)

    def test_failed_join_coverage_marks_missing_sentiment(self):
        sentiment = self.sentiment_frame().copy()
        sentiment["business_id"] = ["x", "y", "z"]
        result = build_guestpulse_dataset(self.profile_frame(), sentiment)
        self.assertEqual(result.join_coverage, 0.0)
        self.assertFalse(result.data["has_sentiment"].any())
        self.assertTrue(any("Sentiment join coverage" in warning for warning in result.warnings))

    def test_duplicate_business_ids_are_deduplicated_with_warning(self):
        profile = pd.concat([self.profile_frame(), self.profile_frame().iloc[[0]]], ignore_index=True)
        result = build_guestpulse_dataset(profile, self.sentiment_frame())
        self.assertEqual(len(result.data), 3)
        self.assertTrue(any("duplicate business_id" in warning for warning in result.warnings))


if __name__ == "__main__":
    unittest.main()
