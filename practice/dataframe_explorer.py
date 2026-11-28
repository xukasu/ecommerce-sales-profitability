
from pathlib import Path

import pandas as pd


# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILE_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "olist_order_items_dataset.csv"
)


def inspect_structure(name, data):
    """Display the structure of a pandas object."""
    print(f"\n--- {name} ---")
    print(f"Object Type: {type(data).__name__}")
    print(f"Shape: {data.shape}")
    print(f"Dimensions: {data.ndim}")


def calculate_percentage(numerator, denominator):
    """Calculate a percentage while handling zero denominators."""
    return (
        numerator / denominator * 100
        if denominator != 0
        else None
    )


def format_percentage(value):
    """Format a percentage or display N/A."""
    return f"{value:.2f}%" if pd.notna(value) else "N/A"


def main():
    """Explore DataFrames and calculate freight-related metrics."""

    # Load dataset
    df = pd.read_csv(FILE_PATH, encoding="utf-8-sig")

    # Task B: Investigate data structures
    price_series = df["price"]
    price_df = df[["price"]]
    financial_df = df[["price", "freight_value"]]

    inspect_structure("Original DataFrame", df)
    inspect_structure("Price Series", price_series)
    inspect_structure("Price DataFrame", price_df)
    inspect_structure("Financial DataFrame", financial_df)

    # Task C: Investigate indexes
    print("\n--- Index Analysis ---")

    print(f"Original Index: {df.index}")
    print(f"Original Index Unique: {df.index.is_unique}")

    order_index_df = df.set_index("order_id")

    print(f"Order ID Index Unique: {order_index_df.index.is_unique}")

    # Task D: Create calculated columns
    df["total_item_value"] = (
        df["price"] + df["freight_value"]
    )

    df["freight_to_price_pct"] = (
        df["freight_value"]
        / df["price"].where(df["price"] != 0)
        * 100
    )

    df["freight_share_pct"] = (
        df["freight_value"]
        / df["total_item_value"].where(df["total_item_value"] != 0)
        * 100
    )

    # Task E: Calculate aggregate financial metrics
    total_sales = df["price"].sum()
    total_freight = df["freight_value"].sum()
    total_item_value = df["total_item_value"].sum()

    overall_freight_to_price = calculate_percentage(
        total_freight, total_sales
    )

    overall_freight_share = calculate_percentage(
        total_freight, total_item_value
    )

    average_freight_to_price = df["freight_to_price_pct"].mean()
    average_freight_share = df["freight_share_pct"].mean()

    # Display financial metrics
    print("\n--- Financial Summary ---")

    print(f"Total Merchandise Value: R${total_sales:,.2f}")
    print(f"Total Freight Charges: R${total_freight:,.2f}")
    print(f"Combined Item Value: R${total_item_value:,.2f}")

    print("\n--- Freight Ratio Analysis ---")

    print(
        "Overall Freight-to-Price Ratio: "
        f"{format_percentage(overall_freight_to_price)}"
    )

    print(
        "Overall Freight Share: "
        f"{format_percentage(overall_freight_share)}"
    )

    print(
        "Average Individual Freight-to-Price Ratio: "
        f"{format_percentage(average_freight_to_price)}"
    )

    print(
        "Average Individual Freight Share: "
        f"{format_percentage(average_freight_share)}"
    )

    # Task F: Display calculated columns
    display_columns = [
        "order_id",
        "price",
        "freight_value",
        "total_item_value",
        "freight_to_price_pct",
        "freight_share_pct"
    ]

    print("\n--- First Ten Calculated Records ---")

    preview = df[display_columns].head(10).round(2)

    print(preview.to_string(index=False))

    # Task G: Verify transformed dimensions
    print("\n--- Transformed DataFrame ---")

    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    print(f"Shape: {df.shape}")


if __name__ == "__main__":
    main()
