"""Compare models on Online Retail II, as an example of real data with baskets.

Run with: uv run python studies/online_retail.py
Add --detailed for more measures of embedding quality, and --fast to skip the slowest models.
Add --bias-sweep to also score models that have a popularity bias with it scaled down.
Add --rollup to merge variants of a product (85123A, 85123B) into one item.

Stock codes start with five digits for the product, and a letter suffix marks a variant,
usually a color or design. Without --rollup, the item category is that five-digit product,
so "category prec" is the share of neighbors that are variants of the same product: the
clearest substitutes in this data. Baskets give "co-bought prec", the share of neighbors
bought together with the item in held-out orders: complements.

Two years of orders from a UK online gift shop, mostly to retailers. Each invoice is a
basket. The first run downloads the data (45 MB) to `data/`. Source: Chen, D. (2012).
Online Retail II [Dataset]. UCI Machine Learning Repository,
https://doi.org/10.24432/C5CG6D, licensed under CC BY 4.0.
"""

import io
import shutil
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

import certifi
import polars as pl

from item_embeddings.data import Dataset, filter_rare_items
from item_embeddings.embeddings import nearest_neighbors
from item_embeddings.models.ials import IALS
from item_embeddings.models.item2vec_enhanced import EnhancedItem2Vec
from item_embeddings.models.item2vec_gensim import GensimItem2Vec
from item_embeddings.models.pure_svd import PureSVD
from item_embeddings.models.recent_two_tower import RecentTwoTower
from item_embeddings.models.sasrec import SASRec
from item_embeddings.models.two_tower import TwoTower
from item_embeddings.study import run_study

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ARCHIVE = Path("data/online_retail_ii.zip")


def download() -> None:
    if ARCHIVE.exists():
        return
    print(f"Downloading {URL}")
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    # Download to a temporary name so that an interrupted download is not reused.
    partial = ARCHIVE.with_suffix(".partial")
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(URL, context=context) as response, partial.open("wb") as file:
        shutil.copyfileobj(response, file)
    partial.rename(ARCHIVE)


def load_data(rollup: bool = False) -> tuple[Dataset, dict[str, str]]:
    """Return the dataset and a description for each item ID. With `rollup`, an item is a
    product, with all its variants merged."""
    download()
    workbook = zipfile.ZipFile(ARCHIVE).read("online_retail_II.xlsx")
    # One sheet per year. Read IDs as text: "C" marks a cancelled invoice.
    sheets = pl.read_excel(
        io.BytesIO(workbook),
        sheet_id=0,
        schema_overrides={"Invoice": pl.String, "StockCode": pl.String},
    )
    rows = pl.concat(sheets.values()).filter(
        pl.col("Customer ID").is_not_null(),
        # Real orders only: no cancellations ("C") or adjustments ("A").
        pl.col("Invoice").str.contains(r"^\d+$"),
        pl.col("Quantity") > 0,
        pl.col("Price") > 0,
        # Products have five-digit codes. Others are postage, fees, discounts, and so on.
        pl.col("StockCode").str.contains(r"^\d{5}"),
    )
    product = pl.col("StockCode").str.slice(0, 5)
    rows = rows.with_columns(item_id=product if rollup else pl.col("StockCode"))
    events = rows.select(
        "item_id",
        user_id="Customer ID",
        timestamp="InvoiceDate",
        basket_id="Invoice",
    ).unique(["basket_id", "item_id"], keep="first", maintain_order=True)

    # Descriptions vary slightly between orders, so use each item's most common one.
    descriptions = (
        rows.group_by("item_id", "Description")
        .len()
        .sort("len", descending=True)
        .unique("item_id", keep="first")
    )
    items = None
    if not rollup:
        items = rows.select("item_id", category=product).unique("item_id")
    return Dataset(events, items), dict(descriptions.select("item_id", "Description").iter_rows())


if __name__ == "__main__":
    rollup = "--rollup" in sys.argv
    dataset, descriptions = load_data(rollup)
    # The canonical Item2Vec is left out: with baskets of 20 or more items, it builds tens of
    # millions of pairs and would take far longer than the rest. Gensim trains the same way.
    # LightGCN is left out: it is slow and did not earn its place elsewhere (see JOURNAL.md).
    models = {
        "gensim baskets": GensimItem2Vec(sequences="baskets"),
        "gensim histories": GensimItem2Vec(sequences="histories", window=20),
        "enhanced baskets": EnhancedItem2Vec(sequences="baskets"),
        "enhanced histories": EnhancedItem2Vec(sequences="histories"),
        "two tower": TwoTower(),
        "pure svd": PureSVD(),
        "ials": IALS(),
        "sasrec": SASRec(),
        "recent two tower": RecentTwoTower(),
    }
    run_study(
        "Online Retail II" + (" rolled up" if rollup else ""),
        dataset,
        models,
        seeds=[0],
        detailed="--detailed" in sys.argv,
        fast="--fast" in sys.argv,
        bias_scales=(0.5, 0.25, 0.0) if "--bias-sweep" in sys.argv else (),
    )

    events = filter_rare_items(dataset.events, 5)
    embeddings = models["two tower"].fit(events)
    popular = events["item_id"].value_counts().sort("count", "item_id", descending=True)
    print("\nNearest neighbors of popular items (two tower, trained on all events)")
    for item_id in popular["item_id"].head(5):
        neighbors = nearest_neighbors(embeddings, item_id, k=4)["item_id"]
        print(f"{descriptions[item_id]}\n  " + "\n  ".join(descriptions[n] for n in neighbors))
