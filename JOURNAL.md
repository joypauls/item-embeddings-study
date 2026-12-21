# Developer journal

Notes on what we have learned from running the models in this repo. These are impressions from
single, untuned runs, not careful benchmarks, so treat them as hunches to check on your own data.
For how to run things, see the [README](README.md); the exact scores of the latest runs are in
`outputs/`.

Add new entries at the bottom of the log, and update "The picture so far" when a finding changes.

## The picture so far

**There's no single best model. Which one wins depends on what you want from the embeddings.**

| Model | Good at | Weak at |
|---|---|---|
| Item2Vec (PyTorch and Gensim) | Similar-item lookups; rare items get vectors as good as popular ones | Recommendation; it scores below models that account for popularity |
| Enhanced Item2Vec | Cleaner similarity than plain Item2Vec, and a more spread-out space | Still behind the recommendation-focused models |
| Two-tower | Recommending items a user hasn't seen, especially popular ones; scaling down its bias at scoring time trades popular-item accuracy for rare-item recall | Rare items at the default bias; popularity leaks into the vectors despite the separate bias |
| Feature two-tower | Scoring brand-new items from category, subcategory and brand | No better than two-tower on items that already have history, so far |
| Recent two-tower | Matches SASRec on new items for a fraction of the cost, and keeps good item vectors | Suggests things the user already has when the data has no repeats |
| SASRec | Using what the user did most recently; best when order matters | Item-to-item similarity, cost to train, needs plenty of training steps |
| LightGCN | Nothing yet that two-tower doesn't do as well or better | Its long-tail strength came from weak training and vanished once trained better; slow on large graphs |
| PureSVD | Instant to fit; the best recall on mid-popularity and rare items on MovieLens | Recommendation overall: below popularity; weaker neighbors than the learned models |
| iALS | Fits in under a second; strong neighbor lists, the best on sparse data; good on rare items | Recommendation overall: just above popularity on MovieLens and well below on sparse data |
| EASE (baseline) | A very strong recommender for little effort | It isn't an embedding, and it doesn't scale past roughly 10,000 items |

What has held across datasets:

- **Check your models against the simple baselines.** Popularity, "what the user bought
  before" and EASE are hard to beat. Item2Vec often scores near popularity on recommendation.
- **Similarity and recommendation are different skills.** The Item2Vec family makes the best
  neighbor lists, while two-tower, its recent variant, SASRec and EASE recommend better. A model that's great at
  one is often average at the other.
- **Popularity explains most of the gap.** Two-tower and EASE win mostly on popular items. The
  Item2Vec family and LightGCN perform about the same across popular and rare items, so they
  can be the better choice when the catalog's long tail matters.
- **The shape of the space differs a lot.** Item2Vec and Gensim vectors crowd into a narrow cone,
  pointing in similar directions. Enhanced Item2Vec and two-tower spread out. This matters if
  you use the vectors for anything other than ranking neighbors.
- **Recency carries much of the signal when there are no baskets.** Weighting a user's latest
  items more heavily gets most of what a transformer gets, much more cheaply.
- **Data shape matters as much as the model.**
  - When users mostly re-buy the same things, as in Online Retail, "show them what they bought
    before" beats every model. Read the "new" columns to see whether a model finds anything
    beyond that.
  - Without baskets, as in MovieLens and Amazon, the context window over a user's history is
    the setting that matters most. Larger windows helped Item2Vec there.

## By use case

What we've seen for each job embeddings are commonly used for. "Pending" means the run that
answers it is underway or not done yet.

- **Similar items ("more like this", substitutes).**
  - **Strongest:** the two-tower models and the Item2Vec family make the best neighbor lists
    by category precision. Recent two-tower and two-tower led on both Amazon datasets. On
    sparse synthetic data, iALS beat everything, when it didn't collapse.
  - **Weakest:** SASRec, PureSVD and LightGCN.
  - **Takeaway:** a good recommender isn't automatically a good similarity model, so check
    neighbors directly.
- **Complementary items ("goes with", bought together).**
  - **Online Retail:** basket training leads on co-bought precision, but only slightly. When
    customers repeat the same kinds of orders, history and basket context end up nearly the
    same.
  - **Variants are complements or substitutes depending on the buyer.** Shops buy several
    colors together, so variants act as complements. For consumers they're usually
    substitutes.
  - **Still to test:** consumer baskets.
- **Personalized recommendation (what this user wants next).**
  - **Strongest:** two-tower, recent two-tower and EASE, consistently.
  - **Where order matters, as on MovieLens:** SASRec adds a little more. Elsewhere, recency
    weighting gets the same gain for a fraction of the cost.
  - **The Item2Vec family:** it often lands near the popularity baseline.
- **Repeat purchases (restocking, replenishment).**
  - **Strongest:** "what they bought before" beats every model when repeats dominate, as in
    Online Retail.
  - **Takeaway:** handle repeats with a simple rule, and use embeddings for what's new to the
    user.
- **The long tail (rare and niche items).**
  - **Strongest:** the Item2Vec family, PureSVD and BPR-trained LightGCN, which perform about
    the same across popular and rare items.
  - **Weakest:** two-tower, SASRec and EASE, which win mostly on popular items.
  - **The dial:** two-tower's popularity bias can be turned down at scoring time, with no
    retraining. With no bias it matches or beats the Item2Vec family on rare items, and stays
    ahead overall. One model can then serve both "popular picks" and "discovery."
  - **The cost:** it varies by dataset. Half bias cost about 9% of overall recall on Video
    Games and 18% on Sports, where popularity carries more of the signal.
- **New items (no interactions yet).**
  - **ID-only models:** they can't score new items at all.
  - **Feature-based two-tower:** it embeds new items from category, subcategory and brand,
    and beats a simple "matches what you bought before" baseline by about a third on Sports
    & Outdoors.
  - **Takeaway:** features carry real signal, but the gain over simple attribute matching is
    modest.
- **Large, sparse catalogs.**
  - **Strongest:** the two-tower models scale and hold up best.
  - **Cost:** EASE doesn't fit in memory past about 10,000 items, SASRec gets slow, and
    iALS's defaults broke. Defaults tuned on small data don't carry over.

## Datasets

What sets each supported dataset apart, and what it tests. Every study downloads or
generates its own data; see `studies/`.

- **Synthetic** ([all_models.py](studies/all_models.py)). This is the only data where we know
  the true item and user vectors.
  - **Shape.** About 5,000 users and 500 items, with small baskets and about a dozen events per
    user. Every item has plenty of data.
  - **Repeats.** Users re-buy items they already have often, so "seen" recall is near perfect
    for everyone.
  - **Order.** Taste doesn't change over time, so order and recency carry no signal.
  - **Good for:** checking that a model learns the right structure.
- **Sparse synthetic** ([sparse_synthetic.py](studies/sparse_synthetic.py)).
  - **Shape.** The same generator, with a 10× larger catalog, a steeper popularity curve, and
    about three tiny baskets per user. Only about half the items pass the 5-event minimum,
    and most of those have just a handful of events.
  - **Good for:** sparsity and the long tail.
- **MovieLens 100K and 1M** ([movielens.py](studies/movielens.py)). Ratings of 4 or more count
  as interactions.
  - **Shape.** It's dense: few items, and users with long histories, about 50 or more
    positives each.
  - **Repeats and baskets.** There are none, so only "new" recall applies.
  - **Order.** Users rate in bursts, so order and recency matter. This is where SASRec's edge
    is clearest.
  - **Categories.** Genre (the first one listed) is the category, which is noisy because most
    movies have several genres.
- **Online Retail II** ([online_retail.py](studies/online_retail.py)). A UK gift wholesaler with
  mostly business customers.
  - **Baskets.** Large real baskets, often 20 or more items. It's the only real dataset with
    them.
  - **Repeats.** It's dominated by repeat purchases. "What they bought before" beats every
    model.
  - **Categories.** There are no product categories. Stock codes encode variants (color,
    design) of the same product, which gives a substitute signal and a rollup option.
- **Amazon Video Games** ([amazon.py](studies/amazon.py)). Reviews of 4 or 5 stars count as
  interactions.
  - **Shape.** About 94,000 users with short histories, and a long tail of items. Items need
    20 events to be kept, which leaves about 5,000.
  - **Repeats.** There are none, since nobody reviews a game twice.
  - **Categories.** The platform (PC, PlayStation) is the category. It's a strong, coarse
    signal: over half the items share one platform. This dataset separated the models most.
- **Amazon Sports & Outdoors** ([amazon.py](studies/amazon.py), `sports`). Reviews, like Video
  Games.
  - **Catalog.** It's broad and discretionary, from fitness gear to fishing to fan merchandise.
    It's by far the largest dataset: about 400,000 users, and about 22,000 items left after the
    20-event minimum.
  - **Users.** Histories are very short, a handful of events per user, and the catalog has a
    long tail.
  - **Categories.** Kind of activity is the category, with about 200 of them. Subcategory and
    brand are available as item features for new items.
  - **Repeats.** There are none.
  - **Difficulty.** It's the hardest dataset so far: every score is low, and the catalog is
    too large for EASE to run.

## Hypotheses

Our guesses at where each model fits best. They're pointers to test on your own data, not
conclusions.

- **Item2Vec (or Gensim):** "more like this" features, and catalogs where rare items matter as
  much as popular ones. Gensim is the fast default; the PyTorch version is the one to change.
- **Enhanced Item2Vec:** the same uses, when you also feed the vectors to other models (such as
  clustering or features for a classifier), where a spread-out space helps.
- **Two-tower:** recommendation when the order of events doesn't mean much, as with baskets or
  long-lived tastes, and when you want user vectors without per-user parameters.
- **Recent two-tower:** recommendation when tastes drift or sessions matter, on a budget. Try it
  before SASRec.
- **SASRec:** when order really matters, such as sequels, or steps that follow each other, and
  when knowing what not to show again matters. Worth the cost only if it beats the recent
  two-tower on your data.
- **LightGCN:** no situation found yet. Very sparse data was the best remaining guess, and
  it did worse there. A popularity bias like two-tower's is the one untested idea left.
- **PureSVD:** a first embedding in seconds for a new dataset, and long-tail discovery, such
  as a "you might not have seen" row next to a popularity-aware recommender.
- **iALS:** item similarity ("more like this") on sparse catalogs, and a cheap first model for
  any dataset. It probably needs tuning before it can compete on recommendation.
- **EASE:** a baseline for any catalog small enough to fit, and possibly the final answer
  if you only need recommendations, not embeddings.
- **User frequency:** anything with heavy repeat purchases, such as groceries or supplies. Check
  it before building anything.

## Log

### 2026-12-20: first round across five datasets

We ran synthetic data, MovieLens 100K and 1M, Online Retail II (UCI) and Amazon Video Games.

- **Gensim vs. our PyTorch Item2Vec.** Gensim is much faster and slightly better on
  popular items. We never pinned down why, and we stopped digging, since Gensim is only here as
  a reference. The PyTorch version is the one to read and modify.
- **Enhanced Item2Vec.** Sharing one matrix for items and their contexts made the results worse
  until we added a per-item context bias. That bias soaks up popularity, which was the main
  improvement.
- **Two-tower** was the strongest learned model for most of this round. It matches EASE while
  producing real item and user vectors. A linear probe can still read item popularity from
  its vectors, even though the model has a separate popularity bias.
- **SASRec**, a transformer over a user's recent items:
  - **Training length.** It first looked broken on the small datasets: it only learned
    popularity. The cause was too few training steps, not a bug, and a minimum number of
    steps fixed it.
  - **Results.** Once trained, it ties the best models on new items. It's best when items the
    user already has count, because it knows what they did last.
  - **Weaknesses.** Its item vectors are the weakest for similarity lookups, and it's by far
    the slowest model.
- **Online Retail** is dominated by repeat purchases, and no model beats user frequency
  overall.
- **Amazon** has little repetition and is sparse. It separated the models more than the other
  datasets did, and the gap between Item2Vec and the popularity-aware models was largest there.

Open questions:

- Would LightGCN, or other graph models, help the long tail where two-tower is weak?
- How much of SASRec's advantage comes from the transformer, and how much from knowing what's
  recent? Two-tower with a recency-weighted user vector could answer that.
- None of this is tuned. Some rankings may flip with modest tuning.

### 2026-12-20: recency-weighted two-tower and LightGCN

We ran both on MovieLens 100K and Amazon Video Games, using common default settings with no
tuning.

- **Recent two-tower** is two-tower with one change: a user is a recency-weighted mean of
  their latest items, and training predicts each item from the ones before it.
  - **Recommending new items.** It matches SASRec on items the user hasn't seen and narrowly
    beats it on Amazon, at a fraction of the training time. So most of SASRec's gain there
    comes from recency, not from the transformer.
  - **Where SASRec still wins.** It stays clearly ahead on MovieLens when every held-out item
    counts. Our guess is that it learned not to suggest movies the user just watched, while
    a mean of recent items points straight back at them.
  - **Item vectors.** It keeps two-tower's good vectors, with the best category precision of
    any model on both datasets.
- **LightGCN** used the paper's setup: BPR loss, uniform negatives, three layers.
  - **Recommendation.** It is weak, below popularity on new items on both datasets.
  - **Rare items.** It's the flattest model across popular and rare items, and the best on rare
    items on MovieLens. That's the long-tail behavior we hoped for, but at too high a price
    for now.
  - **Embedding space.** On MovieLens its space collapses to only a few effective dimensions,
    and popularity is easy to read from its vectors.
  - **Cost.** It's slow on Amazon, because every batch runs the whole graph.
  - **Next.** The likely culprits are the training setup (BPR with uniform negatives tends to
    need much more training) rather than the graph idea. Swapping in the sampled softmax
    used by two-tower is the first thing to try during tuning.

Open questions:

- Does LightGCN with sampled softmax keep its long-tail strength and close the gap?
- Does excluding items the user already has close the recent two-tower's gap to SASRec?

### 2026-12-20: LightGCN with two-tower's loss

We made one run on MovieLens 100K to see whether LightGCN was only badly trained. We switched to
the sampled softmax two-tower uses (option `loss="softmax"`) and doubled the epochs.

- **Recommendation.** Results on new items rose from below popularity to just under two-tower.
  So BPR with uniform negatives was holding it back.
- **Rare items.** The edge on rare items disappeared: rare-item recall fell to two-tower's level.
  The earlier flatness came from not learning popularity, not from the graph spreading signal
  to rare items.
- **Popularity.** It has no separate popularity bias, so popularity ends up in the vectors. A
  linear probe recovers it almost perfectly.
- **Verdict.** It's not worth more time for now. The graph adds nothing over two-tower on this
  data. Two things could change that: a popularity bias like two-tower's, or much sparser data.
  The studies keep the paper's BPR setup as the default.

### 2026-12-20: LightGCN on sparse synthetic data

We made one run of a new [sparse synthetic study](studies/sparse_synthetic.py), with one seed.
It has 5,000 items and about 3 short baskets per user, so most items have only a handful of
interactions. If graph propagation helps anywhere, it should be here.

- **LightGCN.** It did worse, not better.
  - **Recommendation.** Both losses score below popularity on new items, while two-tower,
    recent two-tower and EASE beat it.
  - **Neighbors.** Its lists have the worst category precision of any model.
  - **Popularity.** It fills the vectors again.
  - **Verdict.** The sparsity hypothesis didn't hold, so we're shelving LightGCN.
- **Gensim** recommends poorly here, but has the best recall on rare items. Its neighbor
  quality is close to two-tower's. This is again the gap between similarity and
  recommendation.
- **The two two-tower models** tie here, as expected. The synthetic data has no order effects,
  so recency has nothing to add.

### 2026-12-20: PureSVD

We tried [PureSVD](src/item_embeddings/models/pure_svd.py), a 32-dimension truncated SVD of
the user-item matrix with no training. We ran it on MovieLens 100K and the sparse synthetic
data.

- **Recommendation.** It's weak, scoring below popularity on new items on both datasets.
  EASE, the other linear method, is among the best, so "linear" isn't the problem. The low
  rank throws away most of what EASE uses.
- **Rare items.** It shows the long-tail profile again, like Item2Vec and BPR LightGCN. On
  MovieLens it has the best recall of any model on mid-popularity items and nearly the best on
  rare ones, but it's far behind on popular items. That matches the original PureSVD paper,
  which pitched it for the long tail.
- **Neighbors and space.** Its neighbor lists are weaker than the learned models', but its
  space is well spread, with many effective dimensions and low mean cosine.
- **Verdict.** It's not a contender as it stands. The pattern so far is that models which
  don't model popularity explicitly do well on the tail and poorly overall. iALS weights
  missing interactions and regularizes, which is meant to fix exactly this. That makes it the
  natural next try if we want a good classic factorization.


### 2026-12-20: iALS

We tried [iALS](src/item_embeddings/models/ials.py), with Rendle's weighting and
regularization at common-sense defaults (32 dimensions, unobserved weight 0.1). We ran it on
MovieLens 100K and the sparse synthetic data. It fits in well under a second.

- **MovieLens.** It's clearly better than PureSVD: just above popularity on new items. It
  keeps PureSVD's strength on mid-popularity and rare items, but still trails two-tower and
  EASE overall.
- **Sparse synthetic data.** It has the best neighbor lists of any model by a wide margin. It
  also has the best category precision and the best similarity to the true item vectors. As a
  recommender, though, it's far below popularity there.
  - **Popularity.** Its vectors carry almost no popularity: a probe can't recover it. That
    helps the neighbor lists and hurts recommendation, since it has no separate bias to put
    popularity back.
- **Verdict.** It's worth keeping, and it's the best "item similarity" model on sparse data so
  far. Its recommendation results depend mostly on the unobserved weight and the
  regularization, so it belongs in the tuning pass.

### 2026-12-20: Amazon Sports & Outdoors

We made one run with one seed. It's the largest and sparsest dataset yet, and EASE was
skipped because the catalog is too large.

- **The two-tower models lead.** Recent two-tower is first and plain two-tower close behind:
  both recommend about four times as well as popularity, and they have the best neighbor
  lists. Their neighbors look right, for example water filters next to purification tablets
  and the same brand's accessories.
- **SASRec is third,** behind both two-tower models, and it took about 20 minutes to train. Its
  item vectors are again weak for similarity. With histories this short there's little order
  to learn, so recency weighting does as well for much less.
- **The Item2Vec family scores near popularity overall,** but again has the best recall on
  rare items.
- **iALS collapsed.** Its vectors all point the same way: one effective dimension and a mean
  cosine near 1. Our default regularization grows with the number of users and items, which
  is huge here, so the vectors shrink toward a single direction. The defaults that worked on
  small data don't transfer, so it needs settings that account for size before we can judge
  it.
- **PureSVD scores below popularity,** as on the other datasets.

### 2026-12-20: complements, variants and new items

We made three quick runs aimed at retail questions. Each used one seed.

- **Complements vs. substitutes, on Online Retail.** We added co-bought precision, the share
  of an item's neighbors bought in the same held-out basket, and used "variant of the same
  product" as the category.
  - **Basket training.** It leads on co-bought precision, but only slightly: enhanced Item2Vec
    0.54 on baskets vs 0.51 on histories, and Gensim about equal. These customers repeat the
    same kinds of orders, so a history looks like a string of similar baskets.
  - **Variants.** Neighbors that are variants of the same product are rare for every model.
    These are shops stocking every color, so variants are bought together and behave as
    complements, not substitutes. Whether variants are alternatives depends on the buyer,
    and this dataset can't test the consumer case.
- **Rolling up variants, on Online Retail.** Merging color and design variants into one item
  cut the catalog by 14% and changed recall by almost nothing. Few codes are variants, and
  variants here share signal rather than split it. We'd expect a bigger effect where
  variants are alternatives, but the Amazon data is already rolled up (`parent_asin`), so
  it can't show that.
- **New items, on Sports & Outdoors** ([new_items.py](studies/new_items.py)).
  - **Setup.** Items first seen in the last 10% of the time span were held out, and models
    trained on what came before.
  - **Result.** The [feature two-tower](src/item_embeddings/models/feature_two_tower.py)
    embeds a new item from its category, subcategory and brand. It beat the "attribute match"
    baseline (how many of the user's past items share each attribute) by about a third, and
    random by about 17×, ranking among 15,000 new items.
  - **Verdict.** It's a real but modest gain. Features help, and they're the most promising
    path for rare items too, which have the same problem in a milder form.

Open questions:

- Does the feature two-tower also lift rare items in the regular studies, not just new ones?
- How much tail recall can two-tower gain just by scaling down its popularity bias at
  scoring time?

### 2026-12-20: the popularity dial, and feature two-tower as a regular model

We ran both Amazon datasets with `--fast --bias-sweep`, with one seed.

- **The bias dial.** Scoring two-tower with its popularity bias scaled to 0.5, 0.25 and 0
  traces the trade-off between popular and rare items, with no retraining.
  - **Video Games.** With no bias, rare-item recall doubles and beats Gensim, the previous
    tail leader, while overall recall stays ahead of every Item2Vec-family model. Half bias
    costs 9% overall for +46% on rare items.
  - **Sports.** The same shape, but steeper: half bias costs 18% overall.
  - **Takeaway.** The trade-off between the tail and the head isn't a choice of model. It's
    a dial on one model, set per use.
- **Feature two-tower in the regular studies.** It has a popularity bias, like two-tower.
  - **Warm items.** It ties two-tower on Video Games and is slightly behind on Sports, with
    no clear rare-item gain.
  - **Why, we think.** Rare items here still have 20 or more events, and category,
    subcategory and brand are coarse features. Its higher category precision doesn't count,
    since it sees the category.
  - **Brand-new items.** Rerun with the bias, it still beats attribute matching by about a
    quarter (0.016 vs 0.013). Features matter only where IDs have nothing to offer.
- **Next steps if we pursue features.** Richer features (title text, price band), or
  self-supervised feature masking (Yao et al. 2021), which targets exactly this.
