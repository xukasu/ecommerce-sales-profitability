
from pathlib import Path

import pandas as pd


# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILE_PATH = PROJECT_ROOT / "data" / "raw" / "olist_order_items_dataset.csv"


def main():
    """Explore and summarize the Olist order-items dataset."""

    # Load dataset
    df = pd.read_csv(FILE_PATH, encoding="utf-8-sig")

    # Dataset inspection
    print("\n--- First Five Records ---")
    print(df.head())

    print("\n--- Last Five Records ---")
    print(df.tail())

    print("\n--- Dataset Dimensions ---")
    print(f"Rows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")

    print("\n--- Column Names ---")
    print(df.columns.tolist())

    print("\n--- Data Types ---")
    print(df.dtypes)

    print("\n--- Dataset Information ---")
    df.info()

    print("\n--- Descriptive Statistics ---")
    print(df.describe())

    # Calculate commercial metrics
    total_items = df.shape[0]
    total_sales = df["price"].sum()
    total_freight = df["freight_value"].sum()
    average_price = df["price"].mean()
    highest_price = df["price"].max()
    lowest_price = df["price"].min()

    # Calculate distinct counts
    unique_orders = df["order_id"].nunique()
    unique_products = df["product_id"].nunique()
    unique_sellers = df["seller_id"].nunique()

    # Display commercial report
    print("\n--- Commercial Performance Summary ---")

    print(f"Total Order Items: {total_items:,}")
    print(f"Total Item Sales: R${total_sales:,.2f}")
    print(f"Total Freight: R${total_freight:,.2f}")
    print(f"Average Item Price: R${average_price:,.2f}")
    print(f"Highest Item Price: R${highest_price:,.2f}")
    print(f"Lowest Item Price: R${lowest_price:,.2f}")

    print("\n--- Marketplace Summary ---")

    print(f"Unique Orders: {unique_orders:,}")
    print(f"Unique Products: {unique_products:,}")
    print(f"Unique Sellers: {unique_sellers:,}")


if __name__ == "__main__":
    main()
