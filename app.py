from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from guestpulse import (
    CATEGORY_FLAGS,
    GuestPulseDataError,
    build_recommendation,
    category_label,
    load_guestpulse_dataset,
    sentiment_mix,
)


st.set_page_config(
    page_title="GuestPulse AI | Restaurant Performance Demo",
    page_icon="GP",
    layout="wide",
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

MAIN_DATA_PATH = DATA_DIR / "capstone_dashboard_dataset.csv"
VALIDATION_DATA_PATH = DATA_DIR / "anonymous_brand_restaurant_validation.csv"
GUESTPULSE_PROFILE_PATH = DATA_DIR / "yelp_restaurant_business_features.csv"
GUESTPULSE_SENTIMENT_PATH = DATA_DIR / "yelp_business_review_sentiment_summary.csv"


NAV_OPTIONS = [
    "Executive Command Center",
    "Portfolio Intelligence",
    "Restaurant Intelligence",
    "Growth Action Studio",
]


GUESTPULSE_TEMPLATE = """
<style>
    :root {
        --gp-navy: #102a43;
        --gp-blue: #1f4e79;
        --gp-teal: #1f9d8a;
        --gp-amber: #f4a62a;
        --gp-coral: #e76f51;
        --gp-bg: #f7fafc;
        --gp-border: #d9e2ec;
    }
    .stApp { background: var(--gp-bg); color: var(--gp-navy); }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--gp-border);
        border-radius: 8px;
        padding: 14px 16px;
    }
    .gp-hero {
        background: linear-gradient(135deg, #102a43 0%, #1f4e79 58%, #1f9d8a 100%);
        color: #ffffff;
        padding: 28px 30px;
        border-radius: 8px;
        margin-bottom: 18px;
    }
    .gp-hero h1 { margin: 0; color: #ffffff; font-size: 2.2rem; letter-spacing: 0; }
    .gp-hero p { margin: 8px 0 0; max-width: 900px; color: #d9f4ef; }
    .gp-pill {
        display: inline-block;
        border: 1px solid rgba(255,255,255,.45);
        border-radius: 999px;
        padding: 4px 10px;
        font-size: .8rem;
        margin-right: 8px;
        color: #ffffff;
    }
    .gp-panel {
        background: #ffffff;
        border: 1px solid var(--gp-border);
        border-left: 5px solid var(--gp-teal);
        border-radius: 8px;
        padding: 16px 18px;
        margin: 10px 0 16px;
    }
    .gp-panel.attention { border-left-color: var(--gp-coral); }
    .gp-panel.action { border-left-color: var(--gp-amber); }
    .gp-small { color: #52606d; font-size: .92rem; }
    .gp-section-label { color: #1f4e79; font-weight: 700; margin-top: 8px; }
</style>
"""


st.markdown(GUESTPULSE_TEMPLATE, unsafe_allow_html=True)


@st.cache_data
def load_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_guestpulse_cached(profile_path: str, sentiment_path: str):
    return load_guestpulse_dataset(Path(profile_path), Path(sentiment_path))


def clean_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    clean = df.copy()
    for col in columns:
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")
    return clean


def pct(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:.1%}"


def num(value: float, decimals: int = 1) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:,.{decimals}f}"


def hero(title: str, narrative: str) -> None:
    st.markdown(
        f"""
        <div class="gp-hero">
            <span class="gp-pill">GuestPulse AI</span>
            <span class="gp-pill">Public Yelp-derived demonstration data</span>
            <span class="gp-pill">Executive Demo Mode</span>
            <h1>{title}</h1>
            <p>{narrative}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def panel(title: str, body: str, kind: str = "") -> None:
    classes = f"gp-panel {kind}".strip()
    st.markdown(f"<div class='{classes}'><strong>{title}</strong><br>{body}</div>", unsafe_allow_html=True)


def load_guestpulse_or_stop():
    try:
        result = load_guestpulse_cached(str(GUESTPULSE_PROFILE_PATH), str(GUESTPULSE_SENTIMENT_PATH))
    except GuestPulseDataError as exc:
        hero("GuestPulse AI", "The demonstration could not load because required Yelp-based demo data is unavailable.")
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        hero("GuestPulse AI", "The demonstration encountered an unexpected loading problem.")
        st.error(f"GuestPulse data failed to load: {exc}")
        st.stop()

    if result.data.empty:
        st.error("GuestPulse loaded successfully but the joined dataset is empty.")
        st.stop()

    if result.warnings:
        for warning in result.warnings:
            st.warning(warning)

    return result


def format_location(row: pd.Series) -> str:
    city = row.get("city_clean") if pd.notna(row.get("city_clean")) else row.get("city")
    state = row.get("state")
    parts = [str(part) for part in [city, state] if pd.notna(part) and str(part).strip()]
    return ", ".join(parts) if parts else "Unknown market"


def selected_restaurant(df: pd.DataFrame, key: str = "selected_business_id") -> pd.Series:
    default_df = df.sort_values("priority_score", ascending=False)
    default_id = default_df.iloc[0]["business_id"]
    if key not in st.session_state or st.session_state[key] not in set(df["business_id"]):
        st.session_state[key] = default_id

    options = df.assign(option_label=df.apply(lambda row: f"{row['name']} - {format_location(row)}", axis=1))
    option_map = dict(zip(options["option_label"], options["business_id"]))
    current_label = options.loc[options["business_id"] == st.session_state[key], "option_label"].iloc[0]
    label = st.selectbox(
        "Selected restaurant",
        list(option_map.keys()),
        index=list(option_map.keys()).index(current_label),
        key=f"{key}_label",
    )
    st.session_state[key] = option_map[label]
    return df.loc[df["business_id"] == st.session_state[key]].iloc[0]


def restaurant_summary_cols(row: pd.Series) -> None:
    cols = st.columns(6)
    cols[0].metric("Rating", num(row.get("stars"), 2))
    cols[1].metric("Reviews", num(row.get("review_count"), 0))
    cols[2].metric("Risk", row.get("guestpulse_risk_level", "N/A"))
    cols[3].metric("Opportunity", row.get("guestpulse_opportunity_level", "N/A"))
    cols[4].metric("Sentiment Sample", num(row.get("sampled_review_count"), 0))
    cols[5].metric("Marketing Gate", row.get("marketing_readiness", "N/A"))


def apply_guestpulse_filters(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df.copy()
    with st.sidebar:
        st.markdown("### GuestPulse Filters")
        search = st.text_input("Search restaurant or city", "")
        states = sorted(filtered["state"].dropna().astype(str).unique().tolist())
        selected_states = st.multiselect("State / market", states, default=[])
        rating_range = st.slider("Rating", 0.0, 5.0, (0.0, 5.0), 0.1)
        max_reviews = int(filtered["review_count"].max()) if filtered["review_count"].notna().any() else 1
        min_reviews = st.number_input("Minimum review volume", min_value=0, max_value=max(max_reviews, 1), value=0, step=25)
        risk_levels = sorted(filtered["guestpulse_risk_level"].dropna().unique().tolist())
        selected_risk = st.multiselect("Risk level", risk_levels, default=[])
        confidence_levels = sorted(filtered["data_confidence"].dropna().unique().tolist())
        selected_confidence = st.multiselect("Data confidence", confidence_levels, default=[])
        opportunity_only = st.checkbox("Opportunity locations only", value=False)

    if search:
        search_value = search.lower()
        haystack = (
            filtered["name"].fillna("").astype(str)
            + " "
            + filtered["city"].fillna("").astype(str)
            + " "
            + filtered["state"].fillna("").astype(str)
        ).str.lower()
        filtered = filtered[haystack.str.contains(search_value, regex=False)]
    if selected_states:
        filtered = filtered[filtered["state"].astype(str).isin(selected_states)]
    filtered = filtered[filtered["stars"].between(rating_range[0], rating_range[1], inclusive="both")]
    filtered = filtered[filtered["review_count"].fillna(0) >= min_reviews]
    if selected_risk:
        filtered = filtered[filtered["guestpulse_risk_level"].isin(selected_risk)]
    if selected_confidence:
        filtered = filtered[filtered["data_confidence"].isin(selected_confidence)]
    if opportunity_only:
        filtered = filtered[filtered["guestpulse_opportunity_level"].isin(["Strong opportunity", "Campaign ready", "Reputation building"])]
    return filtered


def render_executive_command_center(result) -> None:
    df = result.data
    hero(
        "Executive Command Center",
        "A board-ready readout of Yelp-based demonstration signals: where guest sentiment is healthy, where operating risk is rising, and where leaders should focus first.",
    )
    st.caption("Results are Yelp-based demonstration data. Detailed review text is not included in this prototype dataset.")

    risk_mask = df["guestpulse_risk_level"].isin(["High risk", "Medium risk"])
    opportunity_mask = df["guestpulse_opportunity_level"].isin(["Strong opportunity", "Campaign ready", "Reputation building"])
    sentiment = df[["positive_review_percent", "neutral_review_percent", "negative_review_percent"]].mean()

    kpis = st.columns(7)
    kpis[0].metric("Restaurants", f"{len(df):,.0f}")
    kpis[1].metric("Avg Rating", num(df["stars"].mean(), 2))
    kpis[2].metric("At Risk", f"{risk_mask.sum():,.0f}", pct(risk_mask.mean()))
    kpis[3].metric("Growth Opportunity", f"{opportunity_mask.sum():,.0f}", pct(opportunity_mask.mean()))
    kpis[4].metric("Positive", pct(sentiment["positive_review_percent"]))
    kpis[5].metric("Neutral", pct(sentiment["neutral_review_percent"]))
    kpis[6].metric("Negative", pct(sentiment["negative_review_percent"]))

    concern_counts = df["top_concern"].value_counts()
    top_concern_value = concern_counts.index[0] if not concern_counts.empty else "No concern available"
    panel("Top customer or operational concern", top_concern_value, "attention")

    chart_col1, chart_col2 = st.columns(2)
    risk_counts = df["guestpulse_risk_level"].value_counts().reset_index()
    risk_counts.columns = ["Risk level", "Restaurants"]
    fig_risk = px.bar(risk_counts, x="Risk level", y="Restaurants", color="Risk level", title="Risk Distribution")
    chart_col1.plotly_chart(fig_risk, use_container_width=True)

    sentiment_df = pd.DataFrame(
        {
            "Sentiment": ["Positive", "Neutral", "Negative"],
            "Share": [
                sentiment["positive_review_percent"],
                sentiment["neutral_review_percent"],
                sentiment["negative_review_percent"],
            ],
        }
    )
    fig_sentiment = px.bar(sentiment_df, x="Sentiment", y="Share", color="Sentiment", title="Portfolio Sentiment Distribution")
    fig_sentiment.update_layout(yaxis_tickformat=".0%")
    chart_col2.plotly_chart(fig_sentiment, use_container_width=True)

    state_summary = (
        df.groupby("state", dropna=False)
        .agg(
            restaurants=("business_id", "count"),
            avg_rating=("stars", "mean"),
            high_risk_rate=("guestpulse_risk_level", lambda s: s.isin(["High risk", "Medium risk"]).mean()),
            negative_sentiment=("negative_review_percent", "mean"),
        )
        .reset_index()
        .query("restaurants >= 50")
        .sort_values(["high_risk_rate", "negative_sentiment"], ascending=False)
        .head(15)
    )
    fig_state = px.bar(state_summary, x="state", y="high_risk_rate", color="negative_sentiment", title="Market / State Comparison")
    fig_state.update_layout(yaxis_tickformat=".0%")
    st.plotly_chart(fig_state, use_container_width=True)

    attention_col, action_col = st.columns(2)
    with attention_col:
        panel(
            "What Needs Attention",
            "Prioritize restaurants with high negative sentiment, low ratings versus market average, or limited data confidence before approving growth spend.",
            "attention",
        )
        attention_cols = ["name", "city", "state", "stars", "review_count", "negative_review_percent", "guestpulse_risk_level", "top_concern"]
        st.dataframe(
            df.sort_values("priority_score", ascending=False)[attention_cols].head(10),
            width="stretch",
            hide_index=True,
        )
    with action_col:
        actions = [
            "Send high-risk restaurants to field operations for corrective review before promotion.",
            "Launch reputation-building plays for high-rating, low-volume restaurants.",
            "Use campaign-ready restaurants as Thursday demo examples for growth activation.",
        ]
        panel("Top three recommended executive actions", "<br>".join(f"{idx}. {action}" for idx, action in enumerate(actions, 1)), "action")
        st.metric("Join Coverage", pct(result.join_coverage), f"{result.matched_sentiment_rows:,.0f} of {result.total_profile_rows:,.0f}")


def render_portfolio_intelligence(result) -> None:
    df = result.data
    hero(
        "Portfolio Intelligence",
        "Filter the restaurant portfolio, compare risk and opportunity pockets, and select a location for deeper GuestPulse analysis.",
    )
    filtered = apply_guestpulse_filters(df)
    if filtered.empty:
        st.warning("No restaurants match the current filters. Adjust the filters to continue the demo.")
        return

    if filtered["data_confidence"].str.startswith("Limited").mean() > 0.1:
        st.warning("Some restaurants have limited sentiment coverage. Low-sample locations should be monitored rather than treated as firm conclusions.")

    st.metric("Filtered Restaurants", f"{len(filtered):,.0f}", f"{len(filtered) / len(df):.1%} of portfolio")

    viz_col1, viz_col2 = st.columns(2)
    fig_scatter = px.scatter(
        filtered,
        x="review_count",
        y="stars",
        color="guestpulse_risk_level",
        size="sampled_review_count",
        hover_data=["name", "city", "state", "negative_review_percent", "guestpulse_opportunity_level"],
        log_x=True,
        title="Risk / Opportunity View",
    )
    viz_col1.plotly_chart(fig_scatter, use_container_width=True)

    opportunity_counts = filtered["guestpulse_opportunity_level"].value_counts().reset_index()
    opportunity_counts.columns = ["Opportunity", "Restaurants"]
    fig_opp = px.bar(opportunity_counts, x="Opportunity", y="Restaurants", color="Opportunity", title="Opportunity Classification")
    viz_col2.plotly_chart(fig_opp, use_container_width=True)

    if {"latitude", "longitude"}.issubset(filtered.columns):
        map_df = filtered.dropna(subset=["latitude", "longitude"]).copy()
        if not map_df.empty:
            fig_map = px.scatter_map(
                map_df,
                lat="latitude",
                lon="longitude",
                color="guestpulse_risk_level",
                hover_data=["name", "city", "state", "stars", "review_count"],
                zoom=3,
                height=430,
                title="Geographic Portfolio Map",
            )
            fig_map.update_layout(map_style="open-street-map", margin={"r": 0, "t": 50, "l": 0, "b": 0})
            st.plotly_chart(fig_map, use_container_width=True)

    table_cols = [
        "business_id",
        "name",
        "city",
        "state",
        "stars",
        "review_count",
        "sampled_review_count",
        "negative_review_percent",
        "guestpulse_risk_level",
        "guestpulse_opportunity_level",
        "data_confidence",
    ]
    st.markdown("#### Searchable Restaurant Table")
    selected_rows = st.dataframe(
        filtered.sort_values("priority_score", ascending=False)[table_cols],
        width="stretch",
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
    )
    if selected_rows.selection.rows:
        selected_idx = selected_rows.selection.rows[0]
        selected_id = filtered.sort_values("priority_score", ascending=False).iloc[selected_idx]["business_id"]
        st.session_state["selected_business_id"] = selected_id
        st.success("Restaurant selected for drilldown. Open Restaurant Intelligence or Growth Action Studio to continue.")

    risk_cols = ["name", "city", "state", "stars", "review_count", "negative_review_percent", "guestpulse_risk_level", "priority_score"]
    high_risk = filtered[filtered["guestpulse_risk_level"].isin(["High risk", "Medium risk"])].sort_values("priority_score", ascending=False)
    high_opp = filtered[filtered["guestpulse_opportunity_level"].isin(["Strong opportunity", "Campaign ready", "Reputation building"])].sort_values("priority_score", ascending=False)
    left, right = st.columns(2)
    left.markdown("#### Highest-risk Locations")
    left.dataframe(high_risk[risk_cols].head(10), width="stretch", hide_index=True)
    right.markdown("#### Strongest-opportunity Locations")
    right.dataframe(high_opp[risk_cols].head(10), width="stretch", hide_index=True)

    panel(
        "Score explanations",
        "Risk levels combine public rating, low-rating flags, closed status, negative sentiment and sample sufficiency. Opportunity levels highlight campaign-ready, reputation-building and monitor-only locations.",
    )


def render_restaurant_intelligence(result) -> None:
    df = result.data
    hero(
        "Restaurant Intelligence",
        "Select one restaurant and translate its aggregate public signals into a concise operational readout.",
    )
    row = selected_restaurant(df)
    st.subheader(row.get("name", "Selected restaurant"))
    st.caption(f"{format_location(row)} | {category_label(row)} | Yelp-based demonstration data")
    restaurant_summary_cols(row)

    if not bool(row.get("has_sentiment")):
        st.warning("This restaurant lacks sentiment information in the demonstration summary file.")
    st.info("Detailed customer-review quotations are not included. Evidence below uses aggregate Yelp-based metrics only.")

    detail_col1, detail_col2 = st.columns(2)
    with detail_col1:
        st.markdown("#### Profile and Market Context")
        profile = pd.DataFrame(
            [
                ["Category", category_label(row)],
                ["Risk classification", row.get("guestpulse_risk_level")],
                ["Opportunity classification", row.get("guestpulse_opportunity_level")],
                ["Rating vs city average", num(row.get("rating_vs_city_avg"), 2)],
                ["Rating vs state average", num(row.get("rating_vs_state_avg"), 2)],
                ["Review count vs city average", num(row.get("review_count_vs_city_avg"), 0)],
                ["Data confidence", row.get("data_confidence")],
            ],
            columns=["Signal", "Value"],
        )
        st.dataframe(profile, width="stretch", hide_index=True)
    with detail_col2:
        st.markdown("#### Sentiment Mix")
        mix = pd.DataFrame({"Sentiment": list(sentiment_mix(row).keys()), "Share": list(sentiment_mix(row).values())})
        fig_mix = px.pie(mix.dropna(), names="Sentiment", values="Share", title="Positive / Neutral / Negative Share")
        st.plotly_chart(fig_mix, use_container_width=True)

    theme_rows = [
        ["Top concern", row.get("top_concern")],
        ["Marketing readiness", row.get("marketing_readiness")],
        ["Low rating flag", "Yes" if row.get("low_rating_flag") == 1 else "No"],
        ["Low review count flag", "Yes" if row.get("low_review_count_flag") == 1 else "No"],
    ]
    for label, flag in CATEGORY_FLAGS.items():
        if row.get(flag) == 1:
            theme_rows.append(["Available category signal", label])
    st.markdown("#### Available Theme Signals")
    st.dataframe(pd.DataFrame(theme_rows, columns=["Signal", "Value"]), width="stretch", hide_index=True)

    recommendation = build_recommendation(row)
    narrative_col1, narrative_col2, narrative_col3 = st.columns(3)
    with narrative_col1:
        panel("What happened", f"{row.get('top_concern')} with {row.get('data_confidence').lower()}.")
    with narrative_col2:
        panel("Why it matters", recommendation["Operational diagnosis"], "attention")
    with narrative_col3:
        panel("Recommended operational action", recommendation["Recommended corrective action"], "action")

    owner_rows = pd.DataFrame(
        [
            ["Suggested owner", recommendation["Suggested action owner"]],
            ["Measurement KPI", recommendation["KPI"]],
            ["Recommended review date", recommendation["Timeframe"]],
            ["Marketing-readiness status", recommendation["Marketing-readiness gate"]],
        ],
        columns=["Decision field", "Recommendation"],
    )
    st.dataframe(owner_rows, width="stretch", hide_index=True)


def render_growth_action_studio(result) -> None:
    df = result.data
    hero(
        "Growth Action Studio",
        "Turn the selected restaurant's public metrics into a transparent, rule-based action concept for human review.",
    )
    row = selected_restaurant(df, "selected_business_id")
    recommendation = build_recommendation(row)

    st.subheader("AI-Assisted Prototype Recommendation")
    st.caption("Rule-based prototype recommendation grounded in available aggregate Yelp metrics. Human approval is required.")

    observed = pd.DataFrame(
        [
            ["Selected restaurant", row.get("name")],
            ["Location", format_location(row)],
            ["Rating", num(row.get("stars"), 2)],
            ["Review count", num(row.get("review_count"), 0)],
            ["Positive sentiment", pct(row.get("positive_review_percent"))],
            ["Neutral sentiment", pct(row.get("neutral_review_percent"))],
            ["Negative sentiment", pct(row.get("negative_review_percent"))],
            ["Data confidence", row.get("data_confidence")],
        ],
        columns=["Observed data", "Value"],
    )
    st.dataframe(observed, width="stretch", hide_index=True)

    interp_col, rec_col = st.columns(2)
    with interp_col:
        st.markdown("#### Analytical Interpretation")
        interpretation = pd.DataFrame(
            [
                ["Business objective", recommendation["Business objective"]],
                ["Customer insight", recommendation["Customer insight"]],
                ["Operational diagnosis", recommendation["Operational diagnosis"]],
                ["Marketing-readiness gate", recommendation["Marketing-readiness gate"]],
                ["Risks and dependencies", recommendation["Risks and dependencies"]],
            ],
            columns=["Field", "Detail"],
        )
        st.dataframe(interpretation, width="stretch", hide_index=True)
    with rec_col:
        st.markdown("#### Prototype Recommendation")
        recommendation_rows = pd.DataFrame([[key, value] for key, value in recommendation.items()], columns=["Field", "Detail"])
        st.dataframe(recommendation_rows, width="stretch", hide_index=True)

    panel("Human decision required", recommendation["Human-approval status"], "attention")


def render_original_dashboard() -> None:
    dashboard_df = load_csv(MAIN_DATA_PATH)
    validation_df = load_csv(VALIDATION_DATA_PATH)

    required_numeric_cols = [
        "stars",
        "review_count",
        "log_review_count",
        "latitude",
        "longitude",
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
    ]

    dashboard_df = clean_numeric(dashboard_df, required_numeric_cols)
    if not validation_df.empty:
        validation_df = clean_numeric(validation_df, validation_df.columns.tolist())

    st.title("Restaurant Performance Risk & Opportunity Dashboard")
    st.caption("A public-data risk screening tool with anonymous brand restaurant validation support.")

    if dashboard_df.empty:
        st.error("Main dashboard dataset was not found. Place capstone_dashboard_dataset.csv inside data/processed/.")
        st.stop()

    filtered_df = apply_original_filters(dashboard_df)

    st.subheader("1. Executive Overview")
    kpi1, kpi2, kpi3, kpi4, kpi5, kpi6 = st.columns(6)
    kpi1.metric("Restaurants", f"{len(filtered_df):,.0f}")
    kpi2.metric("Avg Rating", num(filtered_df["stars"].mean(), 2))
    kpi3.metric("Median Rating", num(filtered_df["stars"].median(), 2))
    kpi4.metric("Avg Review Count", num(filtered_df["review_count"].mean(), 0))
    kpi5.metric("Low-Rating Risk Rate", pct(filtered_df["low_rating_flag"].mean()))
    kpi6.metric("Opportunity Rate", pct(filtered_df["opportunity_flag"].mean()))
    st.info("Use the filters on the left to review restaurant performance signals by market, risk level, rating range, review volume, and category.")

    st.subheader("2. Statistical Validation Summary")
    stat_col1, stat_col2, stat_col3 = st.columns(3)
    stat_col1.metric("Negative Review % Test", "p < 0.001", "High-risk restaurants showed higher negative review share")
    stat_col2.metric("Anonymous Brand Rating Test", "p < 0.001", "Higher internal-risk locations had lower public rating")
    stat_col3.metric("Model ROC AUC", "0.994", "Random Forest model performance")
    with st.expander("View statistical interpretation"):
        st.markdown(
            """
            - The public-data hypothesis test compared negative review percentage between low-rating-risk and non-low-rating-risk restaurants.
            - The anonymous brand restaurant validation test compared guest-facing rating indicators between higher internal-risk and lower internal-risk groups.
            - The ROC AUC result shows that the trained model had strong separation between lower-risk and higher-risk restaurant classes.
            - These tests support the dashboard as a screening and prioritization tool, not as a standalone operational diagnosis.
            """
        )

    st.subheader("3. Risk Segmentation")
    chart_col1, chart_col2 = st.columns(2)
    if "dashboard_risk_level" in filtered_df.columns:
        risk_counts = filtered_df["dashboard_risk_level"].value_counts(dropna=False).rename_axis("Risk Level").reset_index(name="Restaurant Count")
        chart_col1.plotly_chart(px.bar(risk_counts, x="Risk Level", y="Restaurant Count", title="Restaurants by Dashboard Risk Level", text="Restaurant Count"), use_container_width=True)
    if "rating_group" in filtered_df.columns:
        rating_counts = filtered_df["rating_group"].value_counts(dropna=False).rename_axis("Rating Group").reset_index(name="Restaurant Count")
        chart_col2.plotly_chart(px.bar(rating_counts, x="Rating Group", y="Restaurant Count", title="Restaurants by Rating Group", text="Restaurant Count"), use_container_width=True)

    st.subheader("4. Rating and Review Volume Analysis")
    if {"stars", "review_count"}.issubset(filtered_df.columns):
        fig_scatter = px.scatter(
            filtered_df,
            x="review_count",
            y="stars",
            color="dashboard_risk_level" if "dashboard_risk_level" in filtered_df.columns else None,
            hover_data=[col for col in ["name", "city", "state", "stars", "review_count", "dashboard_risk_level"] if col in filtered_df.columns],
            log_x=True,
            title="Rating vs. Review Count",
        )
        fig_scatter.update_layout(xaxis_title="Review Count - Log Scale", yaxis_title="Star Rating")
        st.plotly_chart(fig_scatter, use_container_width=True)

    hist_col1, hist_col2 = st.columns(2)
    hist_col1.plotly_chart(px.histogram(filtered_df, x="stars", nbins=20, title="Rating Distribution"), use_container_width=True)
    hist_col2.plotly_chart(px.histogram(filtered_df[filtered_df["review_count"].notna()], x="review_count", nbins=50, title="Review Count Distribution"), use_container_width=True)

    st.subheader("5. Market and Geography View")
    if "state" in filtered_df.columns and "low_rating_flag" in filtered_df.columns:
        state_summary = (
            filtered_df.groupby("state", dropna=False)
            .agg(
                restaurant_count=("business_id", "count") if "business_id" in filtered_df.columns else ("state", "size"),
                avg_rating=("stars", "mean"),
                low_rating_risk_rate=("low_rating_flag", "mean"),
                avg_review_count=("review_count", "mean"),
            )
            .reset_index()
            .sort_values("restaurant_count", ascending=False)
        )
        market_col1, market_col2 = st.columns(2)
        market_col1.plotly_chart(px.bar(state_summary.head(20), x="state", y="restaurant_count", title="Top States by Restaurant Count", text="restaurant_count"), use_container_width=True)
        min_count = st.slider("Minimum state restaurant count for risk-rate chart", 10, 1000, 100, step=10)
        risk_states = state_summary[state_summary["restaurant_count"] >= min_count].sort_values("low_rating_risk_rate", ascending=False).head(20)
        fig_state_risk = px.bar(risk_states, x="state", y="low_rating_risk_rate", title="Highest Low-Rating Risk Rate by State", text="low_rating_risk_rate")
        fig_state_risk.update_traces(texttemplate="%{text:.1%}")
        fig_state_risk.update_layout(yaxis_tickformat=".0%")
        market_col2.plotly_chart(fig_state_risk, use_container_width=True)
        st.dataframe(state_summary.style.format({"avg_rating": "{:.2f}", "low_rating_risk_rate": "{:.1%}", "avg_review_count": "{:.0f}"}), width="stretch")

    st.subheader("6. Restaurant Map")
    if {"latitude", "longitude"}.issubset(filtered_df.columns):
        map_df = filtered_df.dropna(subset=["latitude", "longitude"]).copy()
        if not map_df.empty:
            fig_map = px.scatter_map(
                map_df,
                lat="latitude",
                lon="longitude",
                color="dashboard_risk_level" if "dashboard_risk_level" in map_df.columns else None,
                hover_data=[col for col in ["name", "city", "state", "stars", "review_count", "dashboard_risk_level"] if col in map_df.columns],
                zoom=3,
                height=550,
                title="Restaurant Locations by Risk Level",
            )
            fig_map.update_layout(map_style="open-street-map", margin={"r": 0, "t": 50, "l": 0, "b": 0})
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.warning("No valid latitude and longitude records available for the current filter selection.")

    st.subheader("7. Category Risk View")
    category_map = {
        "Fast Food": "is_fast_food",
        "Breakfast / Brunch": "is_breakfast_brunch",
        "Coffee / Tea": "is_coffee_tea",
        "Bars": "is_bars",
        "Pizza": "is_pizza",
        "Mexican": "is_mexican",
        "Chinese": "is_chinese",
    }
    category_rows = []
    for label, col in category_map.items():
        if col in filtered_df.columns and "low_rating_flag" in filtered_df.columns:
            temp = filtered_df[filtered_df[col].fillna(0) == 1]
            if len(temp) > 0:
                category_rows.append(
                    {
                        "Category": label,
                        "Restaurant Count": len(temp),
                        "Low-Rating Risk Rate": temp["low_rating_flag"].mean(),
                        "Average Rating": temp["stars"].mean(),
                        "Average Review Count": temp["review_count"].mean(),
                    }
                )
    category_summary = pd.DataFrame(category_rows)
    if not category_summary.empty:
        category_summary = category_summary.sort_values("Low-Rating Risk Rate", ascending=False)
        fig_category = px.bar(category_summary, x="Category", y="Low-Rating Risk Rate", text="Low-Rating Risk Rate", title="Low-Rating Risk Rate by Restaurant Category")
        fig_category.update_traces(texttemplate="%{text:.1%}")
        fig_category.update_layout(yaxis_tickformat=".0%")
        st.plotly_chart(fig_category, use_container_width=True)
        st.dataframe(category_summary.style.format({"Low-Rating Risk Rate": "{:.1%}", "Average Rating": "{:.2f}", "Average Review Count": "{:.0f}"}), width="stretch")
    else:
        st.warning("No category indicator fields are available for the current filter selection.")

    st.subheader("8. Priority Restaurant Lists")
    priority_col1, priority_col2 = st.columns(2)
    priority_cols = [col for col in ["name", "city", "state", "stars", "review_count", "dashboard_risk_level", "basic_risk_score", "rating_vs_city_avg", "review_count_vs_city_avg"] if col in filtered_df.columns]
    if priority_cols:
        high_risk_table = filtered_df.sort_values([col for col in ["basic_risk_score", "review_count"] if col in filtered_df.columns], ascending=False).head(25)
        priority_col1.markdown("**Highest Priority Risk Review**")
        priority_col1.dataframe(high_risk_table[priority_cols], width="stretch")
        opportunity_df = filtered_df[filtered_df["opportunity_flag"] == 1].copy() if "opportunity_flag" in filtered_df.columns else filtered_df.copy()
        opportunity_table = opportunity_df.sort_values([col for col in ["stars", "review_count"] if col in opportunity_df.columns], ascending=False).head(25)
        priority_col2.markdown("**Strongest Opportunity Restaurants**")
        priority_col2.dataframe(opportunity_table[priority_cols], width="stretch")

    render_anonymous_validation(validation_df)

    st.subheader("10. Methodology Summary")
    with st.expander("Open methodology notes"):
        st.markdown(
            """
            **Purpose:** Build a restaurant performance risk and opportunity dashboard using public restaurant data and an anonymized validation layer.

            **Public-data framework:** The dashboard uses restaurant rating, review count, open status, geography, category indicators, and market comparison fields.

            **Risk logic:** Restaurants are grouped into dashboard risk levels using low-rating flags, open status, and engineered risk scoring.

            **Validation approach:** Public health inspection data was explored, but data completeness and matching limitations reduced its usefulness for broad validation. A separate anonymous brand restaurant dataset is used as directional validation to compare public-facing signals against internal performance indicators.

            **Business use:** This dashboard should be used as a first-level screening tool. Restaurants flagged as high risk should be reviewed further with internal operating metrics, customer comments, field observations, and brand standards data.
            """
        )
    st.caption("Prepared for DATA 6999 Capstone Project | Restaurant Performance Risk and Opportunity Model")


def apply_original_filters(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df.copy()
    with st.sidebar:
        st.header("Dashboard Filters")
        if "state" in filtered.columns:
            states = sorted(filtered["state"].dropna().astype(str).unique().tolist())
            selected_states = st.multiselect("State", states, default=[], key="orig_state")
            if selected_states:
                filtered = filtered[filtered["state"].astype(str).isin(selected_states)]
        if "dashboard_risk_level" in filtered.columns:
            risk_levels = sorted(filtered["dashboard_risk_level"].dropna().astype(str).unique().tolist())
            selected_risk = st.multiselect("Risk Level", risk_levels, default=[], key="orig_risk")
            if selected_risk:
                filtered = filtered[filtered["dashboard_risk_level"].astype(str).isin(selected_risk)]
        if "stars" in filtered.columns:
            min_rating = float(np.nanmin(filtered["stars"])) if filtered["stars"].notna().any() else 0.0
            max_rating = float(np.nanmax(filtered["stars"])) if filtered["stars"].notna().any() else 5.0
            rating_range = st.slider("Rating Range", 0.0, 5.0, (max(0.0, min_rating), min(5.0, max_rating)), step=0.1, key="orig_rating")
            filtered = filtered[(filtered["stars"] >= rating_range[0]) & (filtered["stars"] <= rating_range[1])]
        if "review_count" in filtered.columns:
            max_reviews = int(filtered["review_count"].max()) if filtered["review_count"].notna().any() else 0
            min_reviews_selected = st.number_input("Minimum Review Count", min_value=0, max_value=max_reviews if max_reviews > 0 else 1, value=0, step=10, key="orig_min_reviews")
            filtered = filtered[filtered["review_count"] >= min_reviews_selected]
        category_options = {
            "Fast Food": "is_fast_food",
            "Breakfast / Brunch": "is_breakfast_brunch",
            "Coffee / Tea": "is_coffee_tea",
            "Bars": "is_bars",
            "Pizza": "is_pizza",
            "Mexican": "is_mexican",
            "Chinese": "is_chinese",
        }
        available_categories = {label: col for label, col in category_options.items() if col in filtered.columns}
        selected_categories = st.multiselect("Category", list(available_categories.keys()), default=[], key="orig_categories")
        if selected_categories:
            category_cols = [available_categories[label] for label in selected_categories]
            filtered = filtered[filtered[category_cols].fillna(0).sum(axis=1) > 0]
        if "is_open" in filtered.columns:
            open_filter = st.selectbox("Open Status", ["All", "Open Only", "Closed / Inactive Only"], key="orig_open")
            if open_filter == "Open Only":
                filtered = filtered[filtered["is_open"] == 1]
            elif open_filter == "Closed / Inactive Only":
                filtered = filtered[filtered["is_open"] == 0]
    return filtered


def render_anonymous_validation(validation_df: pd.DataFrame) -> None:
    st.subheader("9. Anonymous Brand Restaurant Validation View")
    if validation_df.empty:
        st.warning("Anonymous brand restaurant validation file was not found. Place anonymous_brand_restaurant_validation.csv inside data/processed/.")
        return

    st.markdown("This section uses a separate anonymized brand restaurant dataset for directional validation. The file is not blended into the public restaurant universe.")
    numeric_validation_cols = validation_df.select_dtypes(include=[np.number]).columns.tolist()
    val_kpi1, val_kpi2, val_kpi3, val_kpi4 = st.columns(4)
    val_kpi1.metric("Validation Records", f"{len(validation_df):,.0f}")
    val_kpi2.metric("Internal High-Risk Rate", pct(validation_df["internal_high_risk_flag"].mean()) if "internal_high_risk_flag" in validation_df.columns else "N/A")
    val_kpi3.metric("Avg Overall Quintile", num(validation_df["Overall Quintile"].mean(), 2) if "Overall Quintile" in validation_df.columns else "N/A")
    val_kpi4.metric("Avg Public Rating", num(validation_df["Google Rating L90D"].mean(), 2) if "Google Rating L90D" in validation_df.columns else "N/A")
    if numeric_validation_cols:
        selected_metric = st.selectbox("Select validation metric", numeric_validation_cols, key="validation_metric")
        st.plotly_chart(px.histogram(validation_df, x=selected_metric, title=f"Distribution of {selected_metric}"), use_container_width=True)
        if "Overall Quintile" in validation_df.columns and selected_metric != "Overall Quintile":
            st.plotly_chart(px.box(validation_df, x="Overall Quintile", y=selected_metric, title=f"{selected_metric} by Overall Quintile"), use_container_width=True)
    st.dataframe(validation_df.head(100), width="stretch")


with st.sidebar:
    st.markdown("## GuestPulse AI")
    st.caption("Public Yelp-derived demonstration data")
    query_view = st.query_params.get("view", NAV_OPTIONS[0])
    default_view = query_view if query_view in NAV_OPTIONS else NAV_OPTIONS[0]
    selected_view = st.radio("Experience", NAV_OPTIONS, index=NAV_OPTIONS.index(default_view))

if st.query_params.get("view") != selected_view:
    st.query_params["view"] = selected_view

guestpulse_result = load_guestpulse_or_stop()
if selected_view == "Executive Command Center":
    render_executive_command_center(guestpulse_result)
elif selected_view == "Portfolio Intelligence":
    render_portfolio_intelligence(guestpulse_result)
elif selected_view == "Restaurant Intelligence":
    render_restaurant_intelligence(guestpulse_result)
elif selected_view == "Growth Action Studio":
    render_growth_action_studio(guestpulse_result)
