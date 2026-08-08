from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


PROFILE_COLUMNS = [
    "business_id",
    "name",
    "address",
    "city",
    "city_clean",
    "state",
    "postal_code",
    "latitude",
    "longitude",
    "stars",
    "review_count",
    "is_open",
    "categories",
    "rating_group",
    "review_volume_group",
    "low_rating_flag",
    "low_review_count_flag",
    "closed_flag",
    "basic_risk_score",
    "high_rating_flag",
    "high_review_count_flag",
    "opportunity_flag",
    "state_restaurant_count",
    "city_restaurant_count",
    "state_avg_rating",
    "city_avg_rating",
    "rating_vs_state_avg",
    "rating_vs_city_avg",
    "state_avg_review_count",
    "city_avg_review_count",
    "review_count_vs_state_avg",
    "review_count_vs_city_avg",
    "is_fast_food",
    "is_breakfast_brunch",
    "is_coffee_tea",
    "is_bars",
    "is_pizza",
    "is_mexican",
    "is_chinese",
    "is_american",
]

SENTIMENT_COLUMNS = [
    "business_id",
    "sampled_review_count",
    "avg_review_stars",
    "negative_review_count",
    "neutral_review_count",
    "positive_review_count",
    "negative_review_percent",
    "neutral_review_percent",
    "positive_review_percent",
]

NUMERIC_COLUMNS = [
    "latitude",
    "longitude",
    "stars",
    "review_count",
    "is_open",
    "low_rating_flag",
    "low_review_count_flag",
    "closed_flag",
    "basic_risk_score",
    "high_rating_flag",
    "high_review_count_flag",
    "opportunity_flag",
    "state_restaurant_count",
    "city_restaurant_count",
    "state_avg_rating",
    "city_avg_rating",
    "rating_vs_state_avg",
    "rating_vs_city_avg",
    "state_avg_review_count",
    "city_avg_review_count",
    "review_count_vs_state_avg",
    "review_count_vs_city_avg",
    "is_fast_food",
    "is_breakfast_brunch",
    "is_coffee_tea",
    "is_bars",
    "is_pizza",
    "is_mexican",
    "is_chinese",
    "is_american",
    "sampled_review_count",
    "avg_review_stars",
    "negative_review_count",
    "neutral_review_count",
    "positive_review_count",
    "negative_review_percent",
    "neutral_review_percent",
    "positive_review_percent",
]

CATEGORY_FLAGS = {
    "Fast food": "is_fast_food",
    "Breakfast / brunch": "is_breakfast_brunch",
    "Coffee / tea": "is_coffee_tea",
    "Bars": "is_bars",
    "Pizza": "is_pizza",
    "Mexican": "is_mexican",
    "Chinese": "is_chinese",
    "American": "is_american",
}


@dataclass(frozen=True)
class GuestPulseLoadResult:
    data: pd.DataFrame
    warnings: list[str]
    join_coverage: float
    matched_sentiment_rows: int
    total_profile_rows: int


class GuestPulseDataError(ValueError):
    pass


def _missing_columns(columns: pd.Index, required: list[str]) -> list[str]:
    return [col for col in required if col not in columns]


def validate_source_frames(profile_df: pd.DataFrame, sentiment_df: pd.DataFrame) -> list[str]:
    warnings: list[str] = []
    missing_profile = _missing_columns(profile_df.columns, ["business_id", "name", "city", "state", "stars", "review_count"])
    missing_sentiment = _missing_columns(sentiment_df.columns, ["business_id", "sampled_review_count", "negative_review_percent", "positive_review_percent"])

    if missing_profile:
        raise GuestPulseDataError(f"Restaurant profile file is missing required columns: {', '.join(missing_profile)}")
    if missing_sentiment:
        raise GuestPulseDataError(f"Sentiment summary file is missing required columns: {', '.join(missing_sentiment)}")

    if profile_df["business_id"].isna().any():
        warnings.append("Restaurant profile data contains missing business_id values; those rows are removed.")
    if sentiment_df["business_id"].isna().any():
        warnings.append("Sentiment summary data contains missing business_id values; those rows are removed.")

    profile_dupes = int(profile_df["business_id"].duplicated().sum())
    sentiment_dupes = int(sentiment_df["business_id"].duplicated().sum())

    if profile_dupes:
        warnings.append(f"Restaurant profile data contains {profile_dupes:,} duplicate business_id rows; first records are used.")
    if sentiment_dupes:
        warnings.append(f"Sentiment summary data contains {sentiment_dupes:,} duplicate business_id rows; first records are used.")

    return warnings


def build_guestpulse_dataset(profile_df: pd.DataFrame, sentiment_df: pd.DataFrame) -> GuestPulseLoadResult:
    warnings = validate_source_frames(profile_df, sentiment_df)

    profile_cols = [col for col in PROFILE_COLUMNS if col in profile_df.columns]
    sentiment_cols = [col for col in SENTIMENT_COLUMNS if col in sentiment_df.columns]

    profile_clean = (
        profile_df[profile_cols]
        .dropna(subset=["business_id"])
        .drop_duplicates(subset=["business_id"], keep="first")
        .copy()
    )
    sentiment_clean = (
        sentiment_df[sentiment_cols]
        .dropna(subset=["business_id"])
        .drop_duplicates(subset=["business_id"], keep="first")
        .copy()
    )

    joined = profile_clean.merge(
        sentiment_clean,
        on="business_id",
        how="left",
        validate="one_to_one",
        indicator=True,
    )
    joined["has_sentiment"] = joined["_merge"].eq("both")
    matched_rows = int(joined["has_sentiment"].sum())
    total_rows = len(joined)
    join_coverage = matched_rows / total_rows if total_rows else 0.0
    joined = joined.drop(columns=["_merge"])

    for col in NUMERIC_COLUMNS:
        if col in joined.columns:
            joined[col] = pd.to_numeric(joined[col], errors="coerce")

    for col in ["negative_review_percent", "neutral_review_percent", "positive_review_percent"]:
        if col in joined.columns and joined[col].dropna().gt(1).any():
            joined[col] = joined[col] / 100

    if join_coverage < 0.98:
        warnings.append(f"Sentiment join coverage is {join_coverage:.1%}; some restaurants will show aggregate sentiment as unavailable.")

    joined["guestpulse_risk_level"] = joined.apply(classify_risk, axis=1)
    joined["guestpulse_opportunity_level"] = joined.apply(classify_opportunity, axis=1)
    joined["data_confidence"] = joined.apply(classify_data_confidence, axis=1)
    joined["top_concern"] = joined.apply(top_concern, axis=1)
    joined["marketing_readiness"] = joined.apply(marketing_readiness, axis=1)
    joined["priority_score"] = joined.apply(priority_score, axis=1)

    return GuestPulseLoadResult(
        data=joined,
        warnings=warnings,
        join_coverage=join_coverage,
        matched_sentiment_rows=matched_rows,
        total_profile_rows=total_rows,
    )


def load_guestpulse_dataset(profile_path: Path, sentiment_path: Path) -> GuestPulseLoadResult:
    missing_files = [str(path) for path in [profile_path, sentiment_path] if not path.exists()]
    if missing_files:
        raise GuestPulseDataError(f"Required GuestPulse demonstration file not found: {', '.join(missing_files)}")

    profile_df = pd.read_csv(profile_path, usecols=lambda col: col in PROFILE_COLUMNS)
    sentiment_df = pd.read_csv(sentiment_path, usecols=lambda col: col in SENTIMENT_COLUMNS)
    return build_guestpulse_dataset(profile_df, sentiment_df)


def classify_data_confidence(row: pd.Series) -> str:
    sampled = row.get("sampled_review_count")
    review_count = row.get("review_count")
    if not bool(row.get("has_sentiment", False)):
        return "Limited - no sentiment coverage"
    if pd.isna(sampled) or sampled < 20:
        return "Limited - small sentiment sample"
    if pd.notna(review_count) and review_count < 25:
        return "Moderate - low public review volume"
    return "High - sufficient aggregate coverage"


def classify_risk(row: pd.Series) -> str:
    sampled = row.get("sampled_review_count")
    negative = row.get("negative_review_percent")
    stars = row.get("stars")
    low_rating = row.get("low_rating_flag")
    closed = row.get("closed_flag")

    if pd.notna(closed) and closed == 1:
        return "Inactive / closed"
    if pd.isna(sampled) or sampled < 20:
        return "Monitor"
    if (pd.notna(negative) and negative >= 0.34) or (pd.notna(stars) and stars < 3.0) or low_rating == 1:
        return "High risk"
    if (pd.notna(negative) and negative >= 0.22) or (pd.notna(stars) and stars < 3.5):
        return "Medium risk"
    return "Low risk"


def classify_opportunity(row: pd.Series) -> str:
    sampled = row.get("sampled_review_count")
    stars = row.get("stars")
    review_count = row.get("review_count")
    positive = row.get("positive_review_percent")
    opportunity = row.get("opportunity_flag")

    if pd.isna(sampled) or sampled < 20:
        return "Insufficient data"
    if opportunity == 1:
        return "Strong opportunity"
    if pd.notna(stars) and stars >= 4.2 and pd.notna(positive) and positive >= 0.72:
        return "Campaign ready"
    if pd.notna(stars) and stars >= 4.0 and pd.notna(review_count) and review_count < 75:
        return "Reputation building"
    return "Maintain"


def top_concern(row: pd.Series) -> str:
    sampled = row.get("sampled_review_count")
    if pd.isna(sampled) or sampled < 20:
        return "Insufficient aggregate review sample"

    negative = row.get("negative_review_percent")
    neutral = row.get("neutral_review_percent")
    low_reviews = row.get("low_review_count_flag")
    closed = row.get("closed_flag")

    if closed == 1:
        return "Inactive location status"
    if pd.notna(negative) and negative >= 0.34:
        return "Negative guest sentiment"
    if low_reviews == 1:
        return "Low reputation volume"
    if pd.notna(neutral) and neutral >= 0.35:
        return "Muted guest enthusiasm"
    return "No major aggregate concern"


def marketing_readiness(row: pd.Series) -> str:
    confidence = classify_data_confidence(row)
    risk = classify_risk(row)
    opportunity = classify_opportunity(row)
    negative = row.get("negative_review_percent")

    if confidence.startswith("Limited"):
        return "Monitor - insufficient data"
    if risk == "High risk" or (pd.notna(negative) and negative >= 0.34):
        return "Blocked until corrective action"
    if opportunity in {"Campaign ready", "Strong opportunity"}:
        return "Ready for targeted growth"
    if opportunity == "Reputation building":
        return "Ready for review generation"
    return "Maintain local presence"


def priority_score(row: pd.Series) -> float:
    score = 0.0
    if row.get("guestpulse_risk_level") == "High risk":
        score += 50
    elif row.get("guestpulse_risk_level") == "Medium risk":
        score += 30
    if row.get("guestpulse_opportunity_level") in {"Strong opportunity", "Campaign ready"}:
        score += 30
    if row.get("guestpulse_opportunity_level") == "Reputation building":
        score += 20
    negative = row.get("negative_review_percent")
    review_count = row.get("review_count")
    if pd.notna(negative):
        score += float(negative) * 20
    if pd.notna(review_count):
        score += min(float(review_count) / 1000, 10)
    return round(score, 2)


def category_label(row: pd.Series) -> str:
    for label, col in CATEGORY_FLAGS.items():
        if row.get(col) == 1:
            return label
    categories = row.get("categories")
    if isinstance(categories, str) and categories:
        return categories.split(",")[0].strip()
    return "Restaurant"


def sentiment_mix(row: pd.Series) -> dict[str, float]:
    return {
        "Positive": row.get("positive_review_percent", np.nan),
        "Neutral": row.get("neutral_review_percent", np.nan),
        "Negative": row.get("negative_review_percent", np.nan),
    }


def build_recommendation(row: pd.Series) -> dict[str, str]:
    risk = row.get("guestpulse_risk_level", "Monitor")
    opportunity = row.get("guestpulse_opportunity_level", "Maintain")
    confidence = row.get("data_confidence", "Limited")
    readiness = row.get("marketing_readiness", "Monitor - insufficient data")
    concern = row.get("top_concern", "No major aggregate concern")
    category = category_label(row)
    negative = row.get("negative_review_percent")
    positive = row.get("positive_review_percent")

    if confidence.startswith("Limited"):
        objective = "Build a reliable read on guest experience before committing spend."
        diagnosis = "The aggregate sentiment sample is too thin for a strong operational or marketing conclusion."
        action = "Monitor reviews, request additional customer feedback, and revisit the location once coverage improves."
        priority = "Monitor"
        timeframe = "30 days"
        owner = "Guest Experience Lead"
        kpi = "New review volume and sentiment coverage"
        campaign = "Reputation check-in"
        offer = "No offer until confidence improves"
        message = "Help us understand your latest visit."
        channels = "Owned receipt prompts and local listing updates"
        budget = "$0-$500 demonstration range"
        success = "Review sample reaches 20+ records with stable sentiment mix"
    elif risk == "High risk" or readiness == "Blocked until corrective action":
        objective = "Stabilize guest experience before promotion."
        diagnosis = f"Aggregate data points to {concern.lower()}, with negative sentiment requiring operational review."
        action = "Run a service recovery huddle, inspect recent operating standards, and document corrective actions."
        priority = "High"
        timeframe = "14 days"
        owner = "District Manager"
        kpi = "Negative sentiment percent and average rating movement"
        campaign = "Service recovery follow-up"
        offer = "Soft recovery only after issue resolution"
        message = "We listened, improved, and would value another visit."
        channels = "Local CRM, review response workflow, manager outreach"
        budget = "$500-$1,500 demonstration range"
        success = "Negative sentiment declines and rating gap narrows"
    elif opportunity in {"Campaign ready", "Strong opportunity"}:
        objective = "Convert strong guest reputation into incremental traffic."
        diagnosis = "Ratings and aggregate sentiment suggest this restaurant can support targeted demand generation."
        action = "Launch a focused local campaign while monitoring experience quality."
        priority = "Medium-high"
        timeframe = "21 days"
        owner = "Field Marketing Manager"
        kpi = "Traffic lift, offer redemption, rating stability"
        campaign = f"Local favorite {category.lower()} push"
        offer = "Daypart, loyalty, catering, or limited-time traffic offer"
        message = "A local favorite worth adding to this week's plans."
        channels = "Local paid social, loyalty audience, listings, email"
        budget = "$1,500-$3,500 demonstration range"
        success = "Traffic lift without negative sentiment deterioration"
    elif opportunity == "Reputation building":
        objective = "Increase public proof where ratings are strong but review depth is low."
        diagnosis = "The restaurant appears well-liked, but public review volume limits confidence and discovery."
        action = "Use compliant review-generation prompts and refresh local listing content."
        priority = "Medium"
        timeframe = "30 days"
        owner = "Restaurant General Manager"
        kpi = "New review count, average rating, positive sentiment share"
        campaign = "Reputation-building sprint"
        offer = "No discount required; focus on feedback capture"
        message = "Tell us how we did after your visit."
        channels = "Receipt prompt, table tent, loyalty follow-up, local listing"
        budget = "$250-$1,000 demonstration range"
        success = "Review count rises while rating remains 4.0+"
    else:
        objective = "Maintain stable performance and watch for emerging signals."
        diagnosis = "Current aggregate signals do not indicate a major risk or growth trigger."
        action = "Keep the location in routine monitoring and review market movement monthly."
        priority = "Normal"
        timeframe = "45 days"
        owner = "Area Operator"
        kpi = "Rating, review count, sentiment mix"
        campaign = "Always-on local presence"
        offer = "Standard local calendar only"
        message = "Consistent local restaurant choice."
        channels = "Listings, organic social, loyalty calendar"
        budget = "$0-$750 demonstration range"
        success = "Stable rating and sentiment trend"

    insight = "Detailed review text is not included in this demonstration dataset; this recommendation uses aggregate Yelp-based metrics."
    if pd.notna(positive) and pd.notna(negative):
        insight = f"Aggregate sentiment mix shows {positive:.1%} positive and {negative:.1%} negative reviews."

    return {
        "Business objective": objective,
        "Customer insight": insight,
        "Operational diagnosis": diagnosis,
        "Recommended corrective action": action,
        "Suggested action owner": owner,
        "Priority": priority,
        "Timeframe": timeframe,
        "KPI": kpi,
        "Marketing-readiness gate": readiness,
        "Target customer": f"Local guests considering {category.lower()} occasions",
        "Local campaign concept": campaign,
        "Offer strategy": offer,
        "Campaign message": message,
        "Suggested channels": channels,
        "Call to action": "Review, approve, and assign the action plan before launch.",
        "Suggested demonstration budget range": budget,
        "Measurement approach": "Compare baseline and post-action rating, review volume, sentiment mix, and traffic proxy metrics where available.",
        "Success metrics": success,
        "Risks and dependencies": "Aggregate public data should be reviewed with internal operations, staffing, sales, and guest recovery context before action.",
        "Human-approval status": "Human decision required before any operational or marketing execution.",
    }
