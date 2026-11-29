"""Analyze merchandise segments and surface recorded freight anomalies."""

from pathlib import Path
from math import isclose

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILE_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "olist_order_items_dataset.csv"
)

BUDGET_THRESHOLD = 50
STANDARD_THRESHOLD = 200
PREMIUM_THRESHOLD = 500
HIGH_FREIGHT_THRESHOLD = 50
HIGH_FREIGHT_RATIO = 50

DISPLAY_COLUMNS = [
    "order_id",
    "product_id",
    "seller_id",
    "price",
    "freight_value",
    "total_item_value",
    "freight_to_price_pct",
    "freight_share_pct",
]


def calculate_percentage(numerator, denominator):
    """Calculate a percentage with zero-denominator protection."""
    if pd.isna(denominator) or denominator == 0:
        return None

    return numerator / denominator * 100


def format_percentage(value):
    """Format a percentage for reporting."""
    return f"{value:.2f}%" if pd.notna(value) else "N/A"


def format_currency(value):
    """Format a monetary value in Brazilian reais."""
    return f"R${value:,.2f}" if pd.notna(value) else "N/A"


def prepare_data(df):
    """Create calculated financial columns and price classifications."""

    df = df.copy()

    # Identify valid monetary values
    valid_price = (
        df["price"].notna()
        & (df["price"] >= 0)
        & (df["price"] < float("inf"))
    )

    valid_freight = (
        df["freight_value"].notna()
        & (df["freight_value"] >= 0)
        & (df["freight_value"] < float("inf"))
    )

    price = df["price"].where(valid_price)
    freight = df["freight_value"].where(valid_freight)

    # Create calculated financial columns
    df["total_item_value"] = price + freight

    df["freight_to_price_pct"] = (
        freight / price.where(price != 0) * 100
    )

    df["freight_share_pct"] = (
        freight
        / df["total_item_value"].where(df["total_item_value"] != 0)
        * 100
    )

    # Classify transactions
    df["price_segment"] = "Unclassified"

    df.loc[
        valid_price & (price < BUDGET_THRESHOLD),
        "price_segment"
    ] = "Budget"

    df.loc[
        valid_price
        & (price >= BUDGET_THRESHOLD)
        & (price < STANDARD_THRESHOLD),
        "price_segment"
    ] = "Standard"

    df.loc[
        valid_price
        & (price >= STANDARD_THRESHOLD)
        & (price < PREMIUM_THRESHOLD),
        "price_segment"
    ] = "Mid-range"

    df.loc[
        valid_price & (price >= PREMIUM_THRESHOLD),
        "price_segment"
    ] = "Premium"

    # Create a consistent population for financial analysis
    analysis_df = df.loc[valid_price & valid_freight].copy()

    return df, analysis_df


def print_source_preview(df):
    """Print sample source records and inspect the monetary columns."""

    print("\n--- First Ten Rows ---")
    print(df.iloc[:10])

    print("\n--- Last Five Rows ---")
    print(df.iloc[-5:])

    print("\n--- First Five Rows and Three Columns ---")
    print(df.iloc[:5, :3])

    print("\n--- Selected Financial Columns ---")
    print(df.loc[:, ["price", "freight_value"]].head())

    print("\n--- Rows Labeled 10 Through 15 ---")
    print(df.loc[10:15])


def summarize_segment(segment_name, segment_df, original_df):
    """Calculate and report commercial metrics for a segment."""

    item_count = len(segment_df)
    unique_orders = segment_df["order_id"].nunique()

    merchandise_value = segment_df["price"].sum()
    total_freight = segment_df["freight_value"].sum()
    average_price = segment_df["price"].mean()

    overall_freight_ratio = calculate_percentage(
        total_freight,
        merchandise_value
    )

    merchandise_share = calculate_percentage(
        merchandise_value,
        original_df["price"].sum()
    )

    item_share = calculate_percentage(
        item_count,
        len(original_df)
    )

    print(f"\n--- {segment_name} ---")

    print(f"Order Items: {item_count:,}")
    print(f"Unique Orders: {unique_orders:,}")
    print(f"Merchandise Value: {format_currency(merchandise_value)}")
    print(f"Freight Charges: {format_currency(total_freight)}")
    print(f"Average Item Price: {format_currency(average_price)}")

    print(
        "Overall Freight-to-Price Ratio: "
        f"{format_percentage(overall_freight_ratio)}"
    )

    print(
        "Share of Merchandise Value: "
        f"{format_percentage(merchandise_share)}"
    )

    print(
        "Share of Order Items: "
        f"{format_percentage(item_share)}"
    )

    return {
        "item_count": item_count,
        "unique_orders": unique_orders,
        "merchandise_value": merchandise_value,
        "freight_charges": total_freight,
        "average_price": average_price,
        "freight_ratio": overall_freight_ratio,
        "merchandise_share": merchandise_share,
        "item_share": item_share,
    }


def display_transactions(title, data):
    """Display selected transaction information."""

    print(f"\n--- {title} ---")

    print(
        data[DISPLAY_COLUMNS]
        .round(2)
        .to_string(index=False)
    )


def main():
    """Analyze commercial segments within the Olist dataset."""

    raw_df = pd.read_csv(FILE_PATH, encoding="utf-8-sig")

    df, analysis_df = prepare_data(raw_df)

    print("\n--- Dataset Overview ---")
    print(f"Original Records: {len(raw_df):,}")
    print(f"Valid Financial Records: {len(analysis_df):,}")
    print(f"Excluded Financial Records: {len(df) - len(analysis_df):,}")
    print(f"Transformed Shape: {df.shape}")

    print_source_preview(raw_df)

    # Use a consistent eligible population across all segment queries.
    premium_items = analysis_df.loc[
        analysis_df["price"] >= PREMIUM_THRESHOLD
    ]

    budget_items = analysis_df.loc[
        analysis_df["price"] < BUDGET_THRESHOLD
    ]

    high_freight_items = analysis_df.loc[
        analysis_df["freight_value"] > HIGH_FREIGHT_THRESHOLD
    ]

    freight_anomalies = analysis_df.loc[
        analysis_df["freight_value"] > analysis_df["price"]
    ]

    budget_high_freight_items = analysis_df.loc[
        (analysis_df["price"] < BUDGET_THRESHOLD)
        & (
            analysis_df["freight_to_price_pct"]
            > HIGH_FREIGHT_RATIO
        )
    ]

    segments = {
        "Premium Items": premium_items,
        "Budget Items": budget_items,
        "High Freight Items": high_freight_items,
        "Freight Anomalies": freight_anomalies,
        "Budget Items with High Relative Freight":
            budget_high_freight_items,
    }

    segment_results = {}

    for name, segment in segments.items():
        segment_results[name] = summarize_segment(
            name,
            segment,
            analysis_df
        )

    print("\n--- Price Segment Distribution ---")
    print(df["price_segment"].value_counts())

    # Price bands partition the eligible population. Freight filters can overlap.
    classified_item_count = 0
    classified_sales = 0.0

    for name in ["Budget", "Standard", "Mid-range", "Premium"]:
        segment = analysis_df.loc[
            analysis_df["price_segment"] == name
        ]

        classified_item_count += len(segment)
        classified_sales += segment["price"].sum()

    print("\n--- Reconciliation Checks ---")

    print(
        "Order Item Count Reconciled:",
        classified_item_count == len(analysis_df)
    )

    print(
        "Merchandise Value Reconciled:",
        isclose(
            classified_sales,
            analysis_df["price"].sum(),
            rel_tol=0,
            abs_tol=0.01
        )
    )

    # Show the records underlying each reported extreme.
    display_transactions(
        "Ten Highest-Priced Items",
        analysis_df.nlargest(10, "price")
    )

    display_transactions(
        "Ten Lowest-Priced Items",
        analysis_df.nsmallest(10, "price")
    )

    display_transactions(
        "Ten Highest Freight Charges",
        analysis_df.nlargest(10, "freight_value")
    )

    display_transactions(
        "Ten Highest Freight-to-Price Ratios",
        analysis_df.dropna(
            subset=["freight_to_price_pct"]
        ).nlargest(10, "freight_to_price_pct")
    )

    display_transactions(
        "Ten Highest Freight Charges Among Budget Items",
        budget_items.nlargest(10, "freight_value")
    )

    mid_price_items = analysis_df.loc[
        analysis_df["price"].between(100, 300)
    ]

    summarize_segment(
        "Items Priced Between R$100 and R$300",
        mid_price_items,
        analysis_df
    )

    # Recover every eligible item from sellers associated with the five highest-priced items.
    top_five_items = analysis_df.nlargest(5, "price")

    target_sellers = (
        top_five_items["seller_id"]
        .dropna()
        .unique()
    )

    selected_seller_items = analysis_df.loc[
        analysis_df["seller_id"].isin(target_sellers)
    ]

    print("\n--- Selected Seller IDs ---")
    print(target_sellers)

    summarize_segment(
        "Sellers Associated with the Five Highest-Priced Items",
        selected_seller_items,
        analysis_df
    )

    print("\n--- Key Business Findings ---")

    premium = segment_results["Premium Items"]
    budget = segment_results["Budget Items"]
    anomalies = segment_results["Freight Anomalies"]

    print(
        "Premium Merchandise Share: "
        f"{format_percentage(premium['merchandise_share'])}"
    )

    print(
        "Budget Freight Ratio: "
        f"{format_percentage(budget['freight_ratio'])}"
    )

    print(
        "Premium Freight Ratio: "
        f"{format_percentage(premium['freight_ratio'])}"
    )

    print(f"Freight Anomaly Count: {anomalies['item_count']:,}")

    if not analysis_df.empty:
        highest_price_item = analysis_df.nlargest(1, "price").iloc[0]

        print(
            "Highest-Priced Item Also Has Maximum Freight:",
            highest_price_item["freight_value"]
            == analysis_df["freight_value"].max()
        )


if __name__ == "__main__":
    main()
