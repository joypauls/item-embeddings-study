# Studies

| Study | Data | Run with |
|---|---|---|
| [all_models.py](all_models.py) | Synthetic data with known true vectors | `make study` |
| [sparse_synthetic.py](sparse_synthetic.py) | Synthetic data with a large catalog and few events per user | `make sparse` |
| [movielens.py](movielens.py) | MovieLens 100K, or 1M with the argument `1m` | `make movielens` |
| [online_retail.py](online_retail.py) | Online Retail II baskets; `--rollup` merges product variants | `make retail` |
| [amazon.py](amazon.py) | Amazon reviews: `video_games` (default), `sports` or `grocery` | `make amazon ARGS=sports` |
| [instacart.py](instacart.py) | Instacart grocery orders: consumer baskets, for complements vs. substitutes. Download by hand (see the file) | `make instacart` |
| [new_items.py](new_items.py) | Recommending items new to the catalog from their features (Amazon) | `make new-items` |
| [item2vec_baseline.py](item2vec_baseline.py) | Item2Vec on baskets vs. histories, synthetic | |
| [summary.py](summary.py) | One table across all studies run so far, for one metric | `make summary ARGS='"category precision"'` |

Flags, passed through `ARGS` with make:

- `--detailed`: the extra tables described below.
- `--fast`: leave out the slowest models (SASRec, canonical Item2Vec, LightGCN).
- `--bias-sweep`: also score two-tower models with their popularity bias scaled to 0.5,
  0.25 and 0, to see how much rare-item recall you get without retraining.

Findings so far are in the [journal](../JOURNAL.md).

# Reading a study

`run_study` trains every model on the same data and prints a few tables. Higher is better,
except for overlap and time. Every seed's values and the model settings are saved to
`output/`.

## Held-out retrieval

Each user is represented by the mean of the unit-length vectors of their training items,
and items are ranked by dot product with it, plus the item's bias if the model returns
one. Models with their own user encoder, such as `SASRec`, provide each user's vector
instead. The items in the user's latest basket are the right answers, or their latest
event if the data has no baskets. `n_held_out` sets how many to use. With
`evaluate_on="validation"` it is the ones just before those instead: use that while
tuning, and keep `test` for final comparisons.

- **recall**: share of the right answers that appear in the top k
- **ndcg**: the same idea, with more credit for higher positions

Each is reported for three sets of candidates:

- **all**: every item in the vocabulary
- **seen**: only items the user interacted with in training
- **new**: only items they did not

If users never repeat an item, as in MovieLens, there are no "seen" results. Read "new" in
that case, because "all" spends top-k places on items the user already has.

The baselines rank by popularity, by the user's own past counts (ties broken by
popularity), and at random. EASE is a linear recommender that's simple and hard to beat. It
makes no embeddings, so it only shows up here, and it's skipped above `ease_max_items`
(10,000 by default) because it gets slow and memory-hungry.

## Embedding quality and cost

- **category prec**: share of an item's k nearest neighbors in its category. Needs `items`.
  What a category means is up to the study: genre in MovieLens, platform for Amazon video
  games, and the product an item is a variant of in Online Retail. Read it as "neighbors
  are substitutes."
- **co-bought prec**: share of an item's k nearest neighbors bought in the same held-out
  basket as it, counting only items bought with something else. Needs baskets.
- **complement prec**: the same, but only neighbors from a different category count, like
  pasta and sauce. Needs baskets and categories. Both co-bought measures reward popularity:
  giving every item the ten best sellers scored 0.38 on Instacart, above every model.
- **item-context** rows: Gensim's neighbors ranked by item vector against context vector.
  These find items that occur together rather than items that are alike, but they lean
  toward best sellers.
- **item similarity**: rank correlation between learned and true item similarity. Needs
  ground truth.
- **user affinity**: rank correlation between scores and true user-item affinity,
  averaged over users. Needs ground truth.
- **overlap**: share of nearest neighbors in common with the first model at the same seed.
  Coordinates of separately trained embeddings are not comparable, but neighbors are. Two
  equally good models can still differ, so this is not a quality score.
- **seconds**: training time, with one measurement per seed, including data preparation inside `fit`.

## Completing a held-out basket

Only for data with baskets. One random item is hidden from each held-out basket with at
least two known items (up to 20,000 baskets), and the model ranks items for the rest of the
cart: the mean of the cart's unit vectors, plus the bias if there is one. Items already in
the cart don't count. A model that returns a `cart` column, like the complement two-tower,
uses those vectors for the cart.

- **hit rate**: share of carts whose hidden item is in the top k.
- **new category**: the same, for hidden items from a category not already in the cart.
  Needs categories.

The baselines are best sellers and "bought together", which scores items by how often they
shared a training basket with each item in the cart.

## Detailed output

Run a study with `--detailed`, or pass `detailed=True` to `run_study`, to add three tables.
They describe what kind of embeddings each model makes, rather than which is best.

**New items by popularity.** Items are split into thirds by training count. "recall" only
counts right answers from that third, so it shows whether a model can recommend rare items
or mostly wins on popular ones. "category" is category precision for items in that third.

**What linear probes can read from the embeddings.** A linear model is fitted on half the
items and tested on the other half. This measures what information the vectors hold, even
where it doesn't show in nearest neighbors.

- **category probe**: accuracy at predicting the category. Compare with always guessing
  the most common category, which the report prints.
- **popularity probe**: R² for predicting log popularity. High means popularity is built
  into the vectors. That helps retrieval but can crowd neighbors with popular items.
- **true vector probe**: R² for recovering the true item vectors. Synthetic data only.

**Shape of the embedding space.**

- **effective dims**: how many dimensions carry real variation, out of `embedding_dim`.
  Much lower means the space has partly collapsed.
- **mean cosine**: average similarity between two random items. Near 0 uses the whole
  space; high means everything is crowded together.
- **hub share**: share of all nearest-neighbor places taken by the most frequent 1% of
  items. About 0.01 means no hubs; much higher means a few items are everyone's neighbors.

## Keep in mind

- Compare "seen" scores with the random row. Users often have few seen items, so even
  random ranking can score high.
- "User frequency" equals popularity for new items, by construction.
- Cosine scoring ignores popularity, except for models that return a bias. That gives
  them an advantage in retrieval, but not in the embedding quality table. Losing to the
  popularity baseline doesn't by itself mean the embeddings missed users' interests.
- The synthetic data favors these models, because it is generated from the kind of
  similarity they look for. Use it to check that things work, not to pick a model.
- Histories are only as good as your timestamps. If many events share one, or were
  logged in bulk, nearby items aren't related. Try a wider `window`.
- Splits are per user, not by date, so some training data is later than other users'
  held-out data. If you need to simulate deployment, split by date instead.
- Only users with enough baskets (or events) are evaluated: more than twice
  `n_held_out`, since validation and test each take that many and one must remain for
  training.
- Evaluation keeps dense user-by-item and item-by-item matrices in memory. Past about
  10,000 items, lower `max_users` or process them in chunks.
