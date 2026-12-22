# Journal

Running notes from the experiments in this repo. Every result is a single untuned run,
usually with one seed, so treat these as hunches to check on your own data. The latest scores
are in `output/`, and `make summary` lines them up across studies.

New entries go at the bottom. If one changes an earlier conclusion, fix the sections above.

## Where things stand

| Model             | Good for                                                      | Not good for                                     |
| ----------------- | ------------------------------------------------------------- | ------------------------------------------------ |
| Item2Vec, Gensim  | Similar items; rare items get decent vectors                  | Recommendation, where it lands near popularity   |
| Enhanced Item2Vec | Similar items, with a more spread-out space                   | Recommendation                                   |
| Two-tower         | Recommendation; turn the bias down for rare items             | Rare items at full bias                          |
| Recent two-tower  | Best recommender on the Amazon data, much cheaper than SASRec | Re-suggests owned items when nobody repeats      |
| Feature two-tower | Brand-new items; Grocery, where brand drives choice           | Items with history, outside Grocery              |
| SASRec            | Data where order matters (MovieLens)                          | Neighbors; slow to train                         |
| LightGCN          | Nothing so far                                                | Its long-tail edge went away with more training  |
| PureSVD           | Fits instantly; rare items on MovieLens                       | Recommendation and neighbors                     |
| iALS              | Fits in seconds; best neighbors on sparse synthetic data      | Recommendation; defaults collapsed on Sports     |
| EASE (baseline)   | A strong recommender for no effort                            | No embeddings; too big past ~10,000 items        |

What has held on every dataset:

- Popularity, user frequency and EASE are hard to beat. Keep them in every comparison.
- Good neighbors and good recommendations are separate skills. The Item2Vec family does the
  first, two-tower, SASRec and EASE the second.
- Most of the gap between models comes from popular items. Item2Vec, PureSVD and LightGCN
  score about the same on rare items as on popular ones.
- Two-tower's bias can be scaled down when scoring, with no retraining. At zero it matches
  Item2Vec on rare items. Half the bias cost 9% of overall recall on Video Games, 18% on
  Sports and nothing on Grocery.
- Without baskets, recency carries a lot of the signal. A recency-weighted user gets most of
  what SASRec gets.
- When users mostly re-buy (Online Retail, Instacart), "what they bought before" beats every
  model. Look at the "new" columns.

## By use case

- Similar items: two-tower and the Item2Vec family, iALS on sparse data. Check the neighbors
  themselves; a good recommender doesn't guarantee good neighbors.
- "Goes with this product": counting (association rules) beats every embedding on popular
  products. Cosine neighbors find things that are alike, and complements usually aren't.
- Completing a cart: two-tower trained on baskets, scoring the cart's mean vector plus bias.
  It beat counting by about a quarter on Instacart.
- Recommendation: two-tower, recent two-tower or EASE. SASRec only where order matters.
- Repeat purchases: use a rule, and embeddings for what's new to the user.
- New items: feature two-tower. It beats matching attributes, but not by much.
- Large sparse catalogs: two-tower. EASE runs out of memory, SASRec is slow, iALS needs tuning.

## Datasets

| Dataset             | Size after filtering               | Baskets      | Repeats  | Category                    |
| ------------------- | ---------------------------------- | ------------ | -------- | --------------------------- |
| Synthetic           | 5,000 users, 500 items             | small        | many     | true category               |
| Sparse synthetic    | about half of 5,000 items          | ~3 tiny each | few      | true category               |
| MovieLens 100K / 1M | dense, ~50+ positives per user     | no           | no       | first genre (noisy)         |
| Online Retail II    | wholesale gift shop                | 20+ items    | dominant | product root (variants)     |
| Amazon Video Games  | 94,000 users, ~5,000 items         | no           | no       | platform (coarse)           |
| Amazon Sports       | ~400,000 users, 22,000 items       | no           | no       | activity (~200), plus brand |
| Amazon Grocery      | ~400,000 users, 25,000 items       | no           | no       | aisle (~200), plus brand    |
| Instacart           | 20,000 sampled users, 13,500 items | ~10 items    | dominant | aisle (134)                 |

- Synthetic is the only data with known true vectors. Taste doesn't change over time, so
  order means nothing there. Use it to check that things work, not to pick a model.
- MovieLens users rate in bursts, so order matters. It's SASRec's best case.
- In Online Retail, shops buy several colors of one product at once, so variants act as
  complements.
- Video Games separated the models the most. Sports is the hardest: every score is low.
- Grocery neighbors are mostly the same brand or pod format. People re-buy groceries but
  review them once, so the data shows no repeats.
- Instacart is a manual download. Orders have no dates, so the study rebuilds a timeline from
  days between orders.

## Open questions

- Split by date instead of by user, which is closer to deploying a model.
- Measuring complements for rare products. The association-rule answer key only works for
  products with enough sales.
- A tuning pass: iALS on large catalogs, SASRec's training length, the feature model.
- LightGCN with a popularity bias like two-tower's, the one idea not tried.

## Log

### 2026-12-20: features plus recency

[RecentFeatureTwoTower](src/item_embeddings/models/recent_feature_two_tower.py) combines
feature-based items with a recency-weighted user. On Grocery it scored 0.043 recall on new
items, against 0.046 for recent two-tower and 0.044 for feature two-tower. They don't stack,
probably because both pick up "the brands you bought lately."

### 2026-12-21: complements on Instacart

Added complement precision: neighbors bought in the same held-out basket and from a different
aisle. Training two-tower on baskets instead of histories raised co-bought neighbors from
0.154 to 0.176, but all of it was same-aisle (0.17 to 0.25). Complement precision stayed
between 0.085 and 0.097 for every model. For recommendation, baskets and histories tied
(0.069 vs 0.070), and user frequency was far ahead at 0.32.

### 2026-12-21: item-context neighbors

Gensim now exports its context vectors, and studies rank a second set of neighbors by item
vector against context vector. Complement precision jumped from 0.09 to 0.22, but the
neighbors turned out to be bananas, milk and sparkling water. Giving every item the ten best
sellers scores 0.38, so the metric mostly rewards popularity. Requiring a lift of 2 didn't
fix it: with one held-out basket per user, rare items show up too rarely.

### 2026-12-21: known complement pairs

Built an answer key from association rules on 60,000 Instacart users the models never saw: at
least 30 shared orders, a lift of at least 3, different aisles. Share of each product's known
complements found in its top 10:

| Approach                 | All          | Most popular third |
| ------------------------ | ------------ | ------------------ |
| Raw co-occurrence counts | 0.194        | 0.118              |
| Association rules        | 0.144        | 0.125              |
| Gensim item-context      | 0.114        | 0.098              |
| Best sellers             | 0.107        | 0.02               |
| Ordinary neighbors       | 0.05 to 0.08 | about 0.07         |

The key breaks for rare products, where best sellers score 0.44. Drawing Gensim's negatives
in proportion to popularity (exponent 1.0) made item-context worse (0.098).

### 2026-12-21: cart completion

Hid one item from each of about 18,700 held-out orders and ranked every other product for the
rest of the cart. Hit rate in the top 10:

| Approach                     | All   | Hidden item from a new aisle |
| ---------------------------- | ----- | ---------------------------- |
| Two-tower on baskets         | 0.130 | 0.078                        |
| Two-tower on histories       | 0.125 |                              |
| Recent two-tower             | 0.121 |                              |
| Co-occurrence counts, summed | 0.105 | 0.065                        |
| Best sellers                 | 0.078 |                              |

A cart has several items, and averaging their vectors combines them better than adding up
pair counts. Without its bias, two-tower fell below counting overall but was best on rare
hidden items. Gensim, which has no popularity term, lost to best sellers.

### 2026-12-21: a separate "goes with" vector

[ComplementTwoTower](src/item_embeddings/models/complement_two_tower.py) gives each item one
vector for being in the cart and another for being a candidate, so chips can point at salsa
without looking like it. It tied plain two-tower (0.131 vs 0.130, and 0.082 vs 0.078 on new
aisles, within noise for one seed), so it wasn't carried over to the feature model. Cart
completion is now a table in every study with baskets. The first full Instacart run with it
agrees with the trial: two-tower on baskets 0.133, bought-together counts 0.105, best sellers
0.079. Gensim (0.058), iALS (0.053) and PureSVD (0.023) all fall below best sellers.
