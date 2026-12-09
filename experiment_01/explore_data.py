from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
REPORT_PATH = ROOT / "Experiment_1_CSV_JSON_Pandas_Report.pdf"


def build_records() -> pd.DataFrame:
    rng = np.random.default_rng(17)
    row_count = 180
    products = [
        ("Notebook", "Stationery", 4.50),
        ("Pen Set", "Stationery", 8.25),
        ("Desk Lamp", "Electronics", 32.00),
        ("USB Hub", "Electronics", 21.50),
        ("Water Bottle", "Lifestyle", 16.75),
        ("Travel Mug", "Lifestyle", 19.25),
    ]
    selected_products = rng.integers(0, len(products), size=row_count)
    rows = []
    for index, product_index in enumerate(selected_products, start=1):
        product, category, unit_price = products[product_index]
        units = int(rng.integers(1, 8))
        discount = float(rng.choice([0, 0.05, 0.10, 0.15]))
        rows.append(
            {
                "order_id": f"ORD-{index:04d}",
                "order_date": pd.Timestamp("2025-01-01")
                + pd.Timedelta(days=int(rng.integers(0, 180))),
                "region": str(rng.choice(["North", "South", "East", "West"])),
                "customer_id": f"C-{int(rng.integers(1, 61)):03d}",
                "product": product,
                "category": category,
                "units": units,
                "unit_price": unit_price,
                "discount_pct": discount,
                "revenue": round(units * unit_price * (1 - discount), 2),
            }
        )
    return pd.DataFrame(rows)


def save_source_files(records: pd.DataFrame) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    csv_records = records.copy()
    csv_records["order_date"] = csv_records["order_date"].dt.strftime("%Y-%m-%d")
    csv_records.to_csv(DATA_DIR / "orders.csv", index=False)

    json_records = []
    for row in records.to_dict(orient="records"):
        json_records.append(
            {
                "order_id": row["order_id"],
                "order_date": row["order_date"].strftime("%Y-%m-%d"),
                "customer": {"id": row["customer_id"], "region": row["region"]},
                "items": [
                    {
                        "product": row["product"],
                        "category": row["category"],
                        "units": row["units"],
                        "unit_price": row["unit_price"],
                        "discount_pct": row["discount_pct"],
                        "revenue": row["revenue"],
                    }
                ],
            }
        )
    (DATA_DIR / "orders.json").write_text(json.dumps(json_records, indent=2) + "\n")


def load_and_compare() -> tuple[pd.DataFrame, pd.DataFrame]:
    csv_data = pd.read_csv(DATA_DIR / "orders.csv", parse_dates=["order_date"])
    json_data = pd.json_normalize(
        json.loads((DATA_DIR / "orders.json").read_text()),
        record_path="items",
        meta=["order_id", "order_date", ["customer", "id"], ["customer", "region"]],
    ).rename(
        columns={
            "customer.id": "customer_id",
            "customer.region": "region",
        }
    )
    json_data["order_date"] = pd.to_datetime(json_data["order_date"])
    column_order = list(csv_data.columns)
    json_data = json_data[column_order]
    pd.testing.assert_frame_equal(
        csv_data.reset_index(drop=True), json_data.reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        atol=0.01,
    )
    return csv_data, json_data


def add_text_page(pdf: PdfPages, title: str, paragraphs: list[str]) -> None:
    figure = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    figure.text(0.09, 0.93, title, fontsize=19, weight="bold", color="#174a7e")
    y = 0.87
    for paragraph in paragraphs:
        figure.text(
            0.09, y, paragraph, fontsize=11, color="#202830", va="top",
            linespacing=1.5, wrap=True,
        )
        y -= 0.105 if len(paragraph) < 140 else 0.15
    figure.text(0.09, 0.045, "Experiment 1 | Reproducible Pandas analysis", fontsize=8, color="#65727e")
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def add_chart_page(pdf: PdfPages, figure: plt.Figure, title: str) -> None:
    figure.suptitle(title, fontsize=17, weight="bold", color="#174a7e", y=0.98)
    figure.tight_layout(rect=(0.04, 0.04, 0.96, 0.93))
    pdf.savefig(figure, bbox_inches="tight")
    plt.close(figure)


def add_code_pages(pdf: PdfPages) -> None:
    lines = Path(__file__).read_text().splitlines()
    for page_index, start in enumerate(range(0, len(lines), 48), start=1):
        figure = plt.figure(figsize=(8.27, 11.69), facecolor="white")
        figure.text(0.07, 0.96, f"Complete source code ({page_index})", fontsize=14, weight="bold", color="#174a7e")
        chunk = lines[start : start + 48]
        code = "\n".join(f"{line_number + start:03d}  {line}" for line_number, line in enumerate(chunk))
        figure.text(0.06, 0.92, code, family="monospace", fontsize=7.1, va="top", linespacing=1.25)
        pdf.savefig(figure, bbox_inches="tight")
        plt.close(figure)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    save_source_files(build_records())
    csv_data, json_data = load_and_compare()

    region_sales = csv_data.groupby("region")["revenue"].sum().sort_values(ascending=False)
    monthly_sales = csv_data.assign(month=csv_data["order_date"].dt.to_period("M")).groupby("month")["revenue"].sum()
    category_units = csv_data.groupby("category")["units"].sum().sort_values(ascending=False)
    summary = (
        "CSV and normalized JSON comparison: PASS (180 matching records)\n"
        f"Rows: {len(csv_data)} | Columns: {len(csv_data.columns)}\n"
        f"Date range: {csv_data['order_date'].min().date()} to {csv_data['order_date'].max().date()}\n"
        f"Total revenue: ${csv_data['revenue'].sum():,.2f}\n"
        f"Average order revenue: ${csv_data['revenue'].mean():,.2f}\n"
        f"Missing cells: {int(csv_data.isna().sum().sum())}\n"
        f"Duplicate order IDs: {int(csv_data['order_id'].duplicated().sum())}\n\n"
        f"Revenue by region:\n{region_sales.to_string(float_format=lambda value: f'${value:,.2f}')}\n\n"
        f"Revenue by month:\n{monthly_sales.to_string(float_format=lambda value: f'${value:,.2f}')}\n\n"
        f"Units by category:\n{category_units.to_string()}\n\n"
        "CSV preview:\n" + csv_data.head(8).to_string(index=False)
    )
    (OUTPUT_DIR / "analysis_output.txt").write_text(summary + "\n")
    csv_data.head(10).to_csv(OUTPUT_DIR / "preview.csv", index=False)

    figures = []
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    region_sales.sort_values().plot.barh(ax=axes[0], color="#2878a5")
    axes[0].set_title("Revenue by region")
    axes[0].set_xlabel("Revenue ($)")
    monthly_sales.plot(ax=axes[1], marker="o", color="#e17c35")
    axes[1].set_title("Monthly revenue")
    axes[1].set_ylabel("Revenue ($)")
    axes[1].tick_params(axis="x", rotation=45)
    figures.append((fig, "Sales patterns"))

    fig, ax = plt.subplots(figsize=(8, 5))
    category_units.sort_values().plot.barh(ax=ax, color="#4c956c")
    ax.set_title("Units sold by category")
    ax.set_xlabel("Units")
    figures.append((fig, "Category mix"))
    for index, (figure, name) in enumerate(figures, start=1):
        figure.savefig(FIGURE_DIR / f"figure_{index}_{name.lower().replace(' ', '_')}.png", dpi=160, bbox_inches="tight")

    with PdfPages(REPORT_PATH) as pdf:
        add_text_page(
            pdf,
            "Exploring Structured and Semi-Structured Data",
            [
                "Experiment 1 | CSV/Table and JSON using Pandas",
                "Objective: load equivalent retail order data from a tabular CSV file and nested JSON documents, normalize both sources, and verify that the records agree.",
                "Dataset: 180 synthetic orders, generated deterministically with seed 17. Fields include order date, customer, region, product, category, units, unit price, discount, and revenue.",
                "Method: pandas.read_csv loads the table; pandas.json_normalize expands nested customer and item objects. The resulting frames are aligned and compared with pandas.testing.assert_frame_equal.",
                "Reproducibility: run `python3 experiment_01/explore_data.py` from the repository root. Inputs, text outputs, figures, and this PDF are regenerated locally.",
            ],
        )
        add_text_page(
            pdf,
            "Results and Interpretation",
            [
                f"Parity check: PASS. The CSV and normalized JSON contain {len(csv_data)} matching orders and the same {len(csv_data.columns)} analytical columns.",
                f"Total sales are ${csv_data['revenue'].sum():,.2f}; average order revenue is ${csv_data['revenue'].mean():,.2f}.",
                f"The highest-revenue region is {region_sales.index[0]} (${region_sales.iloc[0]:,.2f}). The leading category by units is {category_units.index[0]} ({category_units.iloc[0]} units).",
                f"Data checks found {int(csv_data.isna().sum().sum())} missing cells and {int(csv_data['order_id'].duplicated().sum())} duplicate order IDs.",
                "Conclusion: CSV offers a direct row-and-column representation, while JSON preserves nested customer and item structure. Pandas can bring both into a common tabular form for validation and analysis.",
            ],
        )
        for figure, title in figures:
            add_chart_page(pdf, figure, title)
        add_text_page(
            pdf,
            "Sample Output",
            [
                f"Rows loaded: {len(csv_data)}",
                "CSV/JSON parity: PASS",
                f"Total revenue: ${csv_data['revenue'].sum():,.2f}",
                f"Missing cells: {int(csv_data.isna().sum().sum())}",
                "A full run log and tabular preview are included in outputs/analysis_output.txt and outputs/preview.csv.",
            ],
        )
        add_code_pages(pdf)

    print(summary)
    print(f"\nPDF report: {REPORT_PATH}")


if __name__ == "__main__":
    main()