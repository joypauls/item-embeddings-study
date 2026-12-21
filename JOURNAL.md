# Developer journal

Notes on what we've learned from running the models in this repo. Everything here comes from
single, untuned runs, so read it as a set of hunches to check on your own data, not as
benchmark results. See the [README](README.md) for how to run things. The exact scores of the
latest runs are in `outputs/`, and `make summary` puts them side by side.

New entries go at the bottom of the log. When a finding changes, update the sections above it
too.

## The picture so far

No model wins everywhere. Which one is best depends on what you want the embeddings for.

| Model | Good at | Weak at |
|---|---|---|
| Item2Vec (PyTorch and Gensim) | Similar-item lookups; rare items get vectors as good as popular ones | Recommendation, where it scores below models that account for popularity |
| Enhanced Item2Vec | Cleaner similarity than plain Item2Vec, and a more spread-out space | Still behind the models built for recommendation |
| Two-tower | Recommending items a user hasn't seen, especially popular ones. Scaling down its bias at scoring time trades popular-item accuracy for rare-item recall | Rare items at the default bias; popularity leaks into the vectors despite the separate bias |
| Feature two-tower | Scoring brand-new items from category, subcategory and brand | No better than two-tower on items that already have history, so far |
| Recent two-tower | Matches SASRec on new items for a fraction of the cost, and keeps good item vectors | Suggests things the user already has when the data has no repeats |
| SASRec | Using what the user did most recently; best when order matters | Item-to-item similarity, training cost, and it needs a lot of training steps |
| LightGCN | Nothing yet that two-tower doesn't do as well or better | Its long-tail strength came from weak training and went away once it trained better; slow on large graphs |
| PureSVD | Instant to fit; the best recall on mid-popularity and rare items on MovieLens | Below popularity on recommendation; weaker neighbors than the learned models |
| iALS | Fits in seconds; the best neighbor lists on sparse synthetic data; good on rare items | Recommendation, and its default settings collapsed on a large dataset |
| EASE (baseline) | A very strong recommender for little effort | Produces no embeddings, and doesn't fit in memory past about 10,000 items |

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

**Complementary items** ("goes with", bought together). On Online Retail, basket training leads
on co-bought precision, but only slightly. Those customers repeat the same kinds of orders, so
history and basket context end up nearly the same. Variants of a product behaved as
complements there, because shops buy several colors at once. For consumers they're usually
substitutes. We haven't tested consumer baskets yet.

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
popularity carries more of the signal.

**New items** (no interactions yet). Models that only learn per-item vectors can't score them
at all. The feature two-tower embeds a new item from its category, subcategory and brand. On
Sports & Outdoors it beats matching attributes against the user's past items by roughly a
quarter to a third. That's real signal, but a modest gain.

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

## Log

### 2026-12-20: first round across five datasets

We ran synthetic data, MovieLens 100K and 1M, Online Retail II (UCI) and Amazon Video Games.

Gensim turned out much faster than our PyTorch Item2Vec and slightly better on popular items.
We never found out why and stopped digging, since Gensim is only here as a reference. The
PyTorch version is the one to read and modify.

Enhanced Item2Vec got worse when we made items and their contexts share one matrix, until we
added a per-item context bias. That bias soaks up popularity, and it was the main improvement.

Two-tower was the strongest learned model this round. It matches EASE while producing real item
and user vectors. A linear probe can still read item popularity from its vectors, even though
the model has a separate popularity bias.

SASRec, a transformer over a user's recent items, first looked broken on the small datasets:
it only learned popularity. It had too few training steps, and setting a minimum fixed it.
Once trained, it ties the best models on new items, and it's best when items the user already
has count, because it knows what they did last. Its item vectors are the weakest for
similarity, and it's by far the slowest model.

Online Retail is dominated by repeat purchases, and no model beats user frequency overall.
Amazon has little repetition and is sparse. It separated the models more than any other
dataset, and the gap between Item2Vec and the models that account for popularity was largest
there.

Open questions:

- Would LightGCN, or other graph models, help the long tail where two-tower is weak?
- How much of SASRec's advantage comes from the transformer, and how much from knowing what's
  recent? Two-tower with a recency-weighted user vector could answer that.
- None of this is tuned, and some rankings may flip with modest tuning.

### 2026-12-20: recency-weighted two-tower and LightGCN

We ran both on MovieLens 100K and Amazon Video Games with common default settings.

Recent two-tower is two-tower with one change: a user is a recency-weighted mean of their
latest items, and training predicts each item from the ones before it. On items the user
hasn't seen it matches SASRec, and narrowly beats it on Amazon, at a fraction of the training
time. So most of SASRec's gain there comes from recency rather than the transformer. SASRec is
still clearly ahead on MovieLens when every held-out item counts. Our guess is that it learned
not to suggest movies the user just watched, while a mean of recent items points straight back
at them. Recent two-tower keeps two-tower's good item vectors, with the best category
precision of any model on both datasets.

LightGCN used the paper's setup: BPR loss, uniform negatives, three layers. It's weak on
recommendation, below popularity on new items on both datasets. It does about as well on rare
items as on popular ones, and it's the best on rare items on MovieLens. That's the behavior we
hoped for, but the overall cost is too high. On MovieLens its space collapses to a few
effective dimensions, and popularity is easy to read from its vectors. It's also slow on
Amazon, because every batch runs over the whole graph. We suspected the training setup rather
than the graph idea, since BPR with uniform negatives tends to need much more training.

Open questions:

- Does LightGCN with sampled softmax keep its long-tail strength and close the gap?
- Does excluding items the user already has close the recent two-tower's gap to SASRec?

### 2026-12-20: LightGCN with two-tower's loss

One run on MovieLens 100K, to see whether LightGCN was only badly trained. We switched to the
sampled softmax two-tower uses (option `loss="softmax"`) and doubled the epochs.

Recall on new items rose from below popularity to just under two-tower, so BPR with uniform
negatives had been holding it back. But its edge on rare items disappeared, and rare-item
recall fell to two-tower's level. The earlier evenness came from not learning popularity, not
from the graph spreading signal to rare items. With no separate bias, popularity ends up in the
vectors, and a linear probe recovers it almost perfectly.

We decided it isn't worth more time for now, since the graph adds nothing over two-tower on
this data. A popularity bias like two-tower's, or much sparser data, could change that. The
studies keep the paper's BPR setup as the default.

### 2026-12-20: LightGCN on sparse synthetic data

One run of a new [sparse synthetic study](studies/sparse_synthetic.py), with one seed. It has
5,000 items and about 3 short baskets per user, so most items have only a handful of
interactions. If graph propagation helps anywhere, it should be here.

It did worse. With either loss, LightGCN scores below popularity on new items, while two-tower,
recent two-tower and EASE beat it. Its neighbor lists have the worst category precision of any
model, and popularity fills its vectors again. The sparsity hypothesis didn't hold, so we
shelved LightGCN.

Gensim recommends poorly here but has the best recall on rare items, and its neighbors are
nearly as good as two-tower's: the same gap between similarity and recommendation as before.
The two two-tower models tie, as expected, since the synthetic data has no order effects.

### 2026-12-20: PureSVD

We tried [PureSVD](src/item_embeddings/models/pure_svd.py), a 32-dimension truncated SVD of the
user-item matrix with no training, on MovieLens 100K and the sparse synthetic data.

It scores below popularity on new items on both. EASE, the other linear method, is among the
best, so being linear isn't the problem; cutting the data down to 32 dimensions throws away
most of what EASE uses. It shows the long-tail profile again, like Item2Vec and BPR LightGCN:
on MovieLens it has the best recall of any model on mid-popularity items and nearly the best on
rare ones, but it's far behind on popular items. The original PureSVD paper pitched it for the
long tail, so that fits. Its neighbor lists are weaker than the learned models', though its
space is well spread out.

It's not a contender as it stands. Models that don't account for popularity keep doing well on
the tail and poorly overall. iALS weights missing interactions and regularizes, which is meant
to fix exactly that, so it was the natural next try.

### 2026-12-20: iALS

We tried [iALS](src/item_embeddings/models/ials.py) with Rendle's weighting and regularization,
at common-sense defaults (32 dimensions, unobserved weight 0.1), on MovieLens 100K and the
sparse synthetic data. It fits in well under a second.

On MovieLens it's clearly better than PureSVD, just above popularity on new items. It keeps
PureSVD's strength on mid-popularity and rare items but still trails two-tower and EASE
overall. On sparse synthetic data it has the best neighbor lists of any model by a wide
margin, with the best category precision and the closest match to the true item vectors. As a
recommender there it's far below popularity. Its vectors carry almost no popularity, which
helps the neighbor lists and hurts recommendation, since it has no separate bias to put
popularity back.

It's worth keeping as the best item-similarity model on sparse data so far. Its recommendation
results depend mostly on the unobserved weight and the regularization, so it belongs in the
tuning pass.

### 2026-12-20: Amazon Sports & Outdoors

One run with one seed. It's the largest and sparsest dataset yet, and EASE was skipped because
the catalog is too large.

The two-tower models lead. Recent two-tower is first and plain two-tower close behind. Both
recommend about four times as well as popularity and have the best neighbor lists. The
neighbors look right, for example water filters next to purification tablets, and the same
brand's accessories together.

SASRec came third and took about 20 minutes to train, and its item vectors are again weak for
similarity. With histories this short there's little order to learn, so recency weighting does
as well for much less. The Item2Vec family scores near popularity overall but again has the
best recall on rare items. PureSVD scores below popularity, as elsewhere.

iALS collapsed: all its vectors point the same way, with one effective dimension and a mean
cosine near 1. Our default regularization grows with the number of users and items, which are
huge here, and that shrinks the vectors toward a single direction. It needs settings that
account for size before we can judge it.

### 2026-12-20: complements, variants and new items

Three quick runs aimed at retail questions, one seed each.

Complements vs. substitutes, on Online Retail. We added co-bought precision, the share of an
item's neighbors bought in the same held-out basket, and used "variant of the same product" as
the category. Basket training leads on co-bought precision, but only slightly: enhanced
Item2Vec scored 0.54 on baskets vs 0.51 on histories, and Gensim was about equal. These
customers repeat the same kinds of orders, so a history looks like a string of similar baskets.
Neighbors that are variants of the same product are rare for every model. These are shops
stocking every color, so variants get bought together and act as complements. Whether variants
are alternatives depends on the buyer, and this dataset can't test the consumer case.

Rolling up variants, on Online Retail. Merging color and design variants into one item cut the
catalog by 14% and barely changed recall. Few codes are variants, and here variants share
signal rather than split it. We'd expect a bigger effect where variants are alternatives, but
the Amazon data is already rolled up (`parent_asin`), so it can't show that.

New items, on Sports & Outdoors ([new_items.py](studies/new_items.py)). Items first seen in the
last 10% of the time span were held out, and the models trained on what came before. The
[feature two-tower](src/item_embeddings/models/feature_two_tower.py) embeds a new item from its
category, subcategory and brand. Ranking among 15,000 new items, it beat attribute matching
(how many of the user's past items share each attribute) by about a third, and random by about
17×. A real but modest gain. Rare items have the same problem in a milder form, so features
looked like the most promising route there too.

Open questions:

- Does the feature two-tower also lift rare items in the regular studies?
- How much tail recall can two-tower gain by scaling down its popularity bias at scoring time?

### 2026-12-20: the popularity dial, and feature two-tower as a regular model

Both Amazon datasets with `--fast --bias-sweep`, one seed.

Scoring two-tower with its popularity bias scaled to 0.5, 0.25 and 0 traces the trade-off
between popular and rare items without retraining. On Video Games, with no bias, rare-item
recall doubles and beats Gensim, the previous tail leader, while overall recall stays ahead of
every Item2Vec-family model. Half bias costs 9% overall for 46% more on rare items. Sports has
the same shape but steeper, with half bias costing 18% overall. So choosing between the head
and the tail doesn't require choosing a model: one model with the bias set per use covers it.

We also added a popularity bias to the feature two-tower and ran it in the regular studies. On
items with history it ties two-tower on Video Games and is slightly behind on Sports, with no
clear gain on rare items. We think that's because rare items here still have 20 or more
events, and category, subcategory and brand are coarse. Its higher category precision doesn't
count, since it sees the category. On brand-new items, rerun with the bias, it still beats
attribute matching by about a quarter (0.016 vs 0.013). Features help only where IDs have
nothing to offer.

If we pursue features further, the options are richer features (title text, price band) or
self-supervised feature masking (Yao et al. 2021), which targets exactly this problem.
