# Item2Vec benchmark

Compares the PyTorch Item2Vec implementation with Gensim, used unmodified as the
reference, on synthetic data with known ground truth.

```sh
uv run python benchmarks/run_item2vec.py --seeds 0 1 2
uv run python benchmarks/run_item2vec.py --corpus histories --window 5
uv run python benchmarks/run_item2vec.py --help
```

Results go to `outputs/item2vec_<corpus>/`, or to `--output`. A rerun overwrites them.

- `metrics.csv`: one row per seed, method, metric, and scope
- `summary.csv`: mean and sample standard deviation across seeds
- `config.json`: settings and package versions

## What is measured

**Items**

- `category_precision@10`: share of an item's 10 nearest neighbors in its category.
- `item_similarity_spearman`: rank correlation between learned and true cosine
  similarity, over all pairs of items.
- `neighbor_overlap_with_gensim@10`: share of nearest neighbors in common with Gensim.
  `gensim_reseeded` is Gensim trained with another seed on the same data. It shows how
  much overlap to expect from a change of seed alone.

**Customers.** A customer's vector is the mean of the unit-length vectors of the items
they bought in training, counting repeat purchases. Items are scored by dot product.

- `affinity_spearman`: rank correlation between scores and true affinity, averaged over
  customers.
- `recall@k`, `ndcg@k`: retrieval of each customer's held-out purchases.

**Cost and coverage**: `train_seconds`, `items_represented`, and `catalog_coverage`.

Retrieval baselines are `popularity` (total training purchases), `customer_frequency`
(the customer's own purchase counts, ties broken by popularity), and `random`.

Customer metrics are reported for three sets of candidates:

- `all`: the whole vocabulary
- `seen`: items the customer bought in training
- `unseen`: all other vocabulary items

## Assumptions

- Within a seed, every method uses the same data, split, vocabulary, candidates, and
  evaluated customers. The script stops if a model does not embed the exact vocabulary.
- Both models share dimension, window, negatives, epochs, and learning rate schedule
  (0.025 falling linearly to 0.0001). Gensim updates one pair at a time, and PyTorch
  updates shuffled mini-batches.
- Models and baselines see training events only. Held-out purchases are used only to
  score results, and ground truth only to compute metrics.
- Retrieval uses each customer's last transaction (`test`) by default. The one before it
  (`validation`) is not trained on. Use `--evaluate-on validation` when tuning.
- "Seen" means seen in training. An item bought only in the validation transaction
  counts as unseen when evaluating on test.
- Each seed regenerates the data and retrains the models, so the reported spread covers
  both sources of variation.

## Limitations

- **The data is synthetic and favors these models.** Purchases are generated from the
  kind of latent similarity the models look for. Results may not carry over to real data.
- **Compare `seen` scores with `random`, not with other scopes.** Customers have about 14
  seen candidates on average, so even random ranking gets high recall.
- **`customer_frequency` equals `popularity` on `unseen` by construction.**
- **Cosine scoring ignores popularity**, which strongly drives purchases here. Losing to
  the popularity baseline does not mean the embeddings missed customers' interests.
- **Splits are per customer, not by date**, so some training data is later than other
  customers' held-out data.
- **Customers without enough history are not evaluated**: those with fewer than three
  transactions have nothing held out.
- **Held-out items outside the vocabulary cannot be retrieved** and are dropped.
  `held_out_events_in_vocabulary` reports the share that remains.
- **Training time is a single measurement per seed** on one machine. It includes building
  the corpus. Gensim uses one thread for reproducibility, while PyTorch may use several.
- **Averages hide a difference on the most popular items.** In checks on two datasets,
  category precision for the 10 most popular items was about 0.5 in PyTorch and 0.8 in
  Gensim, although overall precision was equal. The cause is not known. Pair order, batch
  size, and Gensim's cutoff for large logits were ruled out.
