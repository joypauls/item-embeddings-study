import polars as pl

from item_embeddings.models.feature_two_tower import FeatureTwoTower
from item_embeddings.synthetic import SyntheticConfig, generate


def test_new_items_get_vectors_from_features() -> None:
    dataset = generate(SyntheticConfig(n_users=100, n_items=40, n_categories=4))
    items = dataset.items.with_columns(subcategory=pl.col("category"), brand=pl.lit("Acme"))
    model = FeatureTwoTower(embedding_dim=8, epochs=1, min_feature_count=1)
    fitted = model.fit_model(dataset.events, items)
    new = pl.DataFrame(
        {"item_id": ["new 1", "new 2"], "category": items["category"][:2]}
    ).with_columns(subcategory=pl.col("category"), brand=pl.lit("Acme"))
    vectors = fitted.item_vectors(new)
    assert vectors.shape == (2, 8)
    # Unit vectors from the features alone, the same for the same features.
    assert abs(float((vectors[0] ** 2).sum()) - 1) < 1e-5
    if new["category"][0] == new["category"][1]:
        assert (vectors[0] == vectors[1]).all()


def test_fit_returns_embeddings_with_bias() -> None:
    dataset = generate(SyntheticConfig(n_users=100, n_items=40, n_categories=4))
    items = dataset.items.with_columns(subcategory=pl.col("category"), brand=pl.lit("Acme"))
    embeddings = FeatureTwoTower(embedding_dim=8, epochs=1).fit(dataset.events, items)
    assert embeddings["item_id"].to_list() == sorted(set(dataset.events["item_id"]))
    assert {"embedding", "bias"} <= set(embeddings.columns)


def test_recent_feature_two_tower_returns_users_and_items() -> None:
    from item_embeddings.models.recent_feature_two_tower import RecentFeatureTwoTower

    dataset = generate(SyntheticConfig(n_users=100, n_items=40, n_categories=4))
    items = dataset.items.with_columns(subcategory=pl.col("category"), brand=pl.lit("Acme"))
    output = RecentFeatureTwoTower(embedding_dim=8, epochs=1).fit(dataset.events, items)
    assert output.items["item_id"].to_list() == sorted(set(dataset.events["item_id"]))
    assert output.users["user_id"].sort().equals(dataset.events["user_id"].unique().sort())
