# Developer journal

Notes on what we've learned from running the models in this repo. Everything here comes from
single, untuned runs, so read it as a set of hunches to check on your own data, not as
benchmark results. See the [README](README.md) for how to run things. The exact scores of the
latest runs are in `output/`, and `make summary` puts them side by side.

New entries go at the bottom of the log. When a finding changes, update the sections above it
too.

## The picture so far

No model wins everywhere. Which one is best depends on what you want the embeddings for.

| Model                         | Good at                                                                                                                                                 | Weak at                                                                                                   |
| ----------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| Item2Vec (PyTorch and Gensim) | Similar-item lookups; rare items get vectors as good as popular ones                                                                                    | Recommendation, where it scores below models that account for popularity                                  |
| Enhanced Item2Vec             | Cleaner similarity than plain Item2Vec, and a more spread-out space                                                                                     | Still behind the models built for recommendation                                                          |
| Two-tower                     | Recommending items a user hasn't seen, especially popular ones. Scaling down its bias at scoring time trades popular-item accuracy for rare-item recall | Rare items at the default bias; popularity leaks into the vectors despite the separate bias               |
| Feature two-tower             | Scoring brand-new items from category, subcategory and brand; also ahead of two-tower on Grocery, where brand drives choice                             | No better than two-tower on items with history in Video Games and Sports                                  |
| Recent two-tower              | Best on all three Amazon datasets; matches SASRec for a fraction of the cost                                                                     | Suggests things the user already has when the data has no repeats                                         |
| SASRec                        | Using what the user did most recently; best when order matters                                                                                          | Item-to-item similarity, training cost, and it needs a lot of training steps                              |
| LightGCN                      | Nothing yet that two-tower doesn't do as well or better                                                                                                 | Its long-tail strength came from weak training and went away once it trained better; slow on large graphs |
| PureSVD                       | Instant to fit; the best recall on mid-popularity and rare items on MovieLens                                                                           | Below popularity on recommendation; weaker neighbors than the learned models                              |
| iALS                          | Fits in seconds; the best neighbor lists on sparse synthetic data; good on rare items                                                                   | Recommendation, and its default settings collapsed on a large dataset                                     |
| EASE (baseline)               | A very strong recommender for little effort                                                                                                             | Produces no embeddings, and doesn't fit in memory past about 10,000 items                                 |

A few things have held on every dataset so far:

- The simple baselines are hard to beat. Popularity, "what the user bought before" and EASE
  should be in every comparison. Item2Vec often lands near popularity on recommendation.
- Making good neighbor lists and recommending well are different skills. The Item2Vec family
  makes good neighbor lists, while two-tower, its recent variant, SASRec and EASE recommend
  better. A model that's great at one is often average at the other.
- Popularity explains most of the gap between models. Two-tower and EASE win mostly on popular
  items. The Item2Vec family and LightGCN do about as well on rare items as on popular ones,
  which makes them worth a look when the long tail matters.
- The embedding spaces look very different. Item2Vec and Gensim vectors crowd into a narrow
  cone, while enhanced Item2Vec and two-tower spread out. That matters if you use the vectors
  for anything besides ranking neighbors.
- Without baskets, recency carries a lot of the signal. Weighting a user's latest items more
  heavily gets most of what a transformer gets, for much less compute.
- The data matters as much as the model. When users mostly re-buy the same things, as in
  Online Retail, "show them what they bought before" beats every model, so read the "new"
  columns to see whether a model adds anything. Without baskets, as in MovieLens and Amazon,
  the context window over a user's history matters most, and larger windows helped Item2Vec.

## By use case

What we've seen so far for the jobs embeddings usually get used for.

**Similar items** ("more like this", substitutes). The two-tower models and the Item2Vec family
make the best neighbor lists by category precision, and the two-tower models led on both Amazon
datasets. On sparse synthetic data iALS beat everything. SASRec, PureSVD and LightGCN have the
weakest neighbors. A good recommender doesn't automatically give good neighbors, so check them
directly.

**Complementary items** ("goes with", bought together). Nearest neighbors don't find
complements well, whatever the model. On Instacart's consumer baskets, training on baskets
instead of histories makes two-tower's neighbors more often bought together, but nearly all
the gain is items from the same aisle. Neighbors that were bought together *and* come from a
different aisle (pasta and sauce) stay at about 9% for every model. Cosine similarity
rewards items that are alike, and complements aren't. On Online Retail, variants of a product
acted as complements, because shops buy several colors at once.

**Personalized recommendation** (what this user wants next). Two-tower, recent two-tower and
EASE are consistently at the top. Where order matters, as on MovieLens, SASRec adds a little
more. Elsewhere, recency weighting gets the same gain far more cheaply. The Item2Vec family
often lands near the popularity baseline.

**Repeat purchases** (restocking, replenishment). When repeats dominate, as in Online Retail,
"what they bought before" beats every model. Handle repeats with a simple rule and use
embeddings for what's new to the user.

**The long tail** (rare and niche items). The Item2Vec family, PureSVD and BPR-trained LightGCN
do about as well on rare items as on popular ones. Two-tower, SASRec and EASE win mostly on
popular items. Two-tower's popularity bias can be turned down at scoring time without
retraining, though. With no bias it matches or beats the Item2Vec family on rare items and
stays ahead overall, so one model can serve both "popular picks" and "discovery." The cost
varies: half bias gave up about 9% of overall recall on Video Games and 18% on Sports, where
popularity carries more of the signal, and almost nothing on Grocery.

**New items** (no interactions yet). Models that only learn per-item vectors can't score them
at all. The feature two-tower embeds a new item from its category, subcategory and brand. On
Sports & Outdoors it beats matching attributes against the user's past items by roughly a
quarter to a third. That's real signal, but a modest gain. On Grocery, where buyers are loyal to brands, the
same model also beat plain two-tower on items with history.

**Large, sparse catalogs.** The two-tower models scale and hold up best. EASE stops fitting in
memory past about 10,000 items, SASRec gets slow, and iALS's defaults broke. Settings tuned on
small data don't carry over.

## Datasets

What sets each dataset apart, and what it tests. Each study downloads or generates its own
data; see `studies/`.

**Synthetic** ([all_models.py](studies/all_models.py)) is the only data where we know the true
item and user vectors. It has about 5,000 users and 500 items, small baskets, and about a
dozen events per user, so every item has plenty of data. Users re-buy what they already have
often, which makes "seen" recall nearly perfect for everyone. Taste doesn't change over time,
so order and recency carry no signal. It's useful for checking that a model learns the right
structure.

**Sparse synthetic** ([sparse_synthetic.py](studies/sparse_synthetic.py)) uses the same
generator with a catalog ten times larger, a steeper popularity curve, and about three tiny
baskets per user. Only about half the items pass the 5-event minimum, and most of those have
just a handful of events. It tests sparsity and the long tail.

**MovieLens 100K and 1M** ([movielens.py](studies/movielens.py)) count ratings of 4 or more as
interactions. The data is dense: few items, and users with about 50 or more positives each.
There are no repeats or baskets, so only "new" recall applies. Users rate in bursts, so order
and recency matter, and this is where SASRec's edge is clearest. The category is the first
listed genre, which is noisy because most movies have several.

**Online Retail II** ([online_retail.py](studies/online_retail.py)) is a UK gift wholesaler
with mostly business customers. It's the only real dataset with baskets, and they're large,
often 20 or more items. Repeat purchases dominate, and "what they bought before" beats every
model. There are no product categories, but stock codes mark variants (color, design) of the
same product, which the study uses as a category and as a rollup option.

**Amazon Video Games** ([amazon.py](studies/amazon.py)) counts reviews of 4 or 5 stars as
interactions. It has about 94,000 users with short histories and a long tail of items. Items
need 20 events to be kept, which leaves about 5,000. Nobody reviews a game twice, so there are
no repeats. The category is the platform (PC, PlayStation), a strong but coarse signal, since
over half the items share one platform. This dataset separated the models the most.

**Amazon Sports & Outdoors** ([amazon.py](studies/amazon.py), `sports`) is reviews too, from a
broad, discretionary catalog: fitness gear, fishing, fan merchandise. It's by far the largest
dataset, with about 400,000 users and about 22,000 items after the 20-event minimum. Histories
are a handful of events long, and there are no repeats. The category is the kind of activity,
with about 200 of them, and subcategory and brand are available as item features. It's the
hardest dataset so far: every score is low, and the catalog is too large for EASE.

**Instacart** ([instacart.py](studies/instacart.py), downloaded by hand from Kaggle) has real
consumer grocery baskets. The study samples 20,000 of about 200,000 users, which leaves about
13,500 products after the 20-event minimum. The category is the aisle, about 134 of them.
Carts are about ten items, often several from one aisle, and re-buying dominates: user
frequency is twice as good overall as any model. Orders have no dates, so the study rebuilds
a timeline from days between orders.

**Amazon Grocery** ([amazon.py](studies/amazon.py), `grocery`) is about the same size as
Sports: about 400,000 users and 25,000 items after the 20-event minimum, with about 200
aisle categories. It's consumables, and buyers are loyal to brands. The nearest neighbors are
mostly the same brand or the same coffee-pod format. People re-buy groceries constantly, but
a review is written once, so the data shows no repeats.

## Hypotheses

Our guesses at where each model fits best. Test them on your own data before relying on them.

- Item2Vec (or Gensim): "more like this" features, and catalogs where rare items matter as much
  as popular ones. Gensim is the fast default; the PyTorch version is the one to modify.
- Enhanced Item2Vec: the same uses, when you also feed the vectors to other models, such as
  clustering or features for a classifier, where a spread-out space helps.
- Two-tower: recommendation when the order of events doesn't mean much, as with baskets or
  long-lived tastes, and when you want user vectors without per-user parameters.
- Recent two-tower: recommendation when tastes drift or sessions matter, on a budget. Try it
  before SASRec.
- SASRec: when order matters a lot, such as sequels or steps that follow each other, and when
  it matters what not to show again. Worth the cost only if it beats the recent two-tower on
  your data.
- LightGCN: we haven't found a fit. Very sparse data was the best remaining guess, and it did
  worse there. Adding a popularity bias like two-tower's is the one idea we haven't tried.
- PureSVD: a first embedding in seconds for a new dataset, and long-tail discovery, such as a
  "you might not have seen" row next to a popularity-aware recommender.
- iALS: item similarity on sparse catalogs, and a cheap first model for any dataset. It
  probably needs tuning before it can compete on recommendation.
- EASE: a baseline for any catalog small enough to fit, and maybe the final answer if you only
  need recommendations and not embeddings.
- User frequency: anything with heavy repeat purchases, such as groceries or supplies. Check it
  before building anything.

### 2026-12-20: features plus recency

We combined the two best two-tower variations in
[recent_feature_two_tower.py](src/item_embeddings/models/recent_feature_two_tower.py): items
built from ID and features, as in the feature model, and users as a recency-weighted mean of
their latest items, as in recent two-tower. One run on Grocery, one seed.

They didn't stack. The combined model scored 0.043 on new items, against 0.046 for recent
two-tower and 0.044 for the feature model, and it gained nothing on any popularity group. Our
guess is that in Grocery the two capture the same thing: shoppers stick with the brands and
formats they bought recently, and the recency-weighted user already points at them. For items
with history, recent two-tower alone is the better choice here. The feature model is still
the one for brand-new items.

### 2026-12-21: complements on Instacart

One run with `--detailed`, one seed, fast models only. We added complement precision: the
share of an item's neighbors bought in the same held-out basket *and* from a different aisle.
Same-aisle precision reads as substitutes.

Training two-tower on baskets instead of histories raised co-bought neighbors by about 15%
(0.154 to 0.176), but the gain was all same-aisle: same-aisle precision went from 0.17 to 0.25,
and complement precision stayed at 0.090. Grocery carts hold several items from one aisle, so
"bought together" here mostly means "alike." Complement precision was 0.085 to 0.097 for every
learned model, with enhanced Item2Vec on baskets slightly ahead. Nearest neighbors by cosine
find similar items, and complements aren't similar, so this looks like a limit of the method
rather than of any model.

For recommendation, baskets vs. histories made no difference to two-tower (0.069 vs 0.070 on
new items), and recency didn't help (recent two-tower 0.064): grocery shopping is routine.
User frequency was best overall by far (0.32). iALS didn't collapse on this data and had the
best recall on mid-popularity and rare items.

Next idea for complements: Item2Vec trains two vectors per item, one as a target and one as
context, and we only export the first. In word embeddings, comparing a word's target vector
with others' context vectors finds words that occur together rather than words that are
alike. Scoring complements that way may work much better.

### 2026-12-21: item-context neighbors, and a flaw in the complement measure

Gensim now exports each item's context vector too, and studies rank a second set of
neighbors by item vector against context vector. On Instacart (baskets) this looked like a
big win: complement precision rose from 0.09 to 0.22, and same-aisle neighbors fell from 0.19
to 0.06.

Looking at examples changed the picture. The item-context neighbors are mostly staples that
land in every cart: bananas, milk, blueberries, sparkling water. The ordinary neighbors hold
the real complements: salsa and guacamole for tortilla chips, mustard for hot dog buns,
marinara for spaghetti. A baseline that gives every item the ten best sellers as neighbors
scores 0.38 on complement precision, above every model. So the measure mostly rewards
popularity. Requiring a lift of 2 (bought together twice as often as chance) didn't fix it,
because with one held-out basket per user, rare items appear in too few baskets for lift to
mean anything.

What we can say: item-context ranking finds items that co-occur, and ordinary ranking finds
items that are alike plus the obvious pairings. Neither is measured well yet. A sounder test
would build known complement pairs from association rules on a large set of baskets (pairs
with high lift and enough support), then check which model's neighbors recover them.


### 2026-12-21: known complement pairs, and is a complement model worth it?

We built an answer key from association rules on 60,000 Instacart users the models never saw
(about 975,000 orders). A known complement pair needs at least 30 shared orders, a lift of at
least 3, and different aisles; about 5,800 of 13,500 products have at least one. Then we
checked what share of each product's known complements (up to 10) appear in its 10 nearest
neighbors. Nothing was retrained.

Counting beats every embedding. Raw "most often bought together" counts from the training
orders recovered 0.19 of known complements overall, and lift-based association rules 0.14.
The best embedding approach, Gensim's item-context ranking, recovered 0.11. Ordinary
neighbors from every model recovered 0.05 to 0.08, below a baseline that gives every product
the ten best sellers (0.11).

The answer key breaks for rare products. Only best sellers can reach 30 shared orders with a
rare product, so the best-sellers baseline scores 0.44 on the rarest third. On the most popular
third, where best sellers score only 0.02, association rules (0.125) and raw counts (0.118)
still beat item-context ranking (0.098), which beats ordinary neighbors (about 0.07).

A model built for complements, such as two-tower on baskets with separate item and
"goes with" vectors and a popularity bias, would at best match counting where counts are
reliable. Its only likely advantage is rare and new products, which this answer key can't
measure. So we're not building one yet. First the rare-product measurement needs fixing:
an answer key from all other users with a lower support bar, or curated pairs. For now:
association rules for products with enough sales, and item-context embeddings as a fallback.

### 2026-12-21: cart completion, where embeddings win

Two follow-ups on Instacart, no new models except one Gensim retrain.

Drawing Gensim's negatives in proportion to true popularity (exponent 1 instead of 0.75)
should, in theory, make item-context scores track lift. It made them slightly worse on the
known-pairs test (0.098 vs 0.114).

Then a cart-completion test: hide one item from each of about 18,700 held-out orders and rank
every other product for the rest of the cart. This is the question pairwise counting handles
worst, since it can't combine evidence across several items well. Two-tower trained on baskets,
scoring the cart's mean vector with cosine plus its popularity bias, hit the hidden item in
the top 10 for 13.0% of orders. Summed co-occurrence counts got 10.5%, and best sellers 7.8%.
It also won on hidden items from an aisle not already in the cart (7.8% vs 6.5%), the
complement case. Two-tower on histories (12.5%) and recent two-tower (12.1%) were close
behind. Without the bias, two-tower dropped below counting overall but became the best on
rare hidden items: the same dial as elsewhere. Gensim, which has no popularity term, lost to
best sellers.

So for "what goes with this one product", counting is hard to beat on popular products. For
"what completes this cart", two-tower on baskets beats it by about a quarter. The next
model to try gives two-tower a separate "goes with" vector per item, so that a cart can point
at complements that don't resemble its items.

### 2026-12-21: a separate "goes with" vector

[ComplementTwoTower](src/item_embeddings/models/complement_two_tower.py) is two-tower on
baskets with two vectors per item: one for when the item is in the cart, and one for when it's
a candidate. The idea was that chips could point toward salsa without the two looking alike.
One run on Instacart.

It tied two-tower on baskets at cart completion (13.1% vs 13.0%), and its lead on hidden items
from an aisle not in the cart (8.2% vs 7.8%) is within noise for one seed. On single-product
known pairs it was slightly worse (0.066 vs 0.076). With a popularity bias and a cart averaged
over several items, two-tower's single vector already represents "goes with" well enough.

We didn't carry the change over to the feature two-tower, since it didn't help here. Where
complements stand: association rules for "goes with this product" on popular products, and
two-tower trained on baskets for "completes this cart", which beats counting by about a
quarter. A dedicated complement model hasn't earned its place.
