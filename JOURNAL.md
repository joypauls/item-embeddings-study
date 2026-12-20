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
| Two-tower | Recommending items a user hasn't seen, especially popular ones | Rare items; popularity leaks into the vectors despite the separate bias |
| SASRec | Using what the user did most recently; best when order matters | Item-to-item similarity, cost to train, needs plenty of training steps |
| EASE (baseline) | A very strong recommender for little effort | It isn't an embedding, and it doesn't scale past roughly 10,000 items |

What has held across datasets:

- **Check your models against the simple baselines.** Popularity, "what the user bought
  before" and EASE are hard to beat. Item2Vec often scores near popularity on recommendation.
- **Similarity and recommendation are different skills.** The Item2Vec family makes the best
  neighbor lists, while two-tower, SASRec and EASE recommend better. A model that's great at
  one is often average at the other.
- **Popularity explains most of the gap.** Two-tower and EASE win mostly on popular items. The
  Item2Vec family performs about the same across popular and rare items, so it can be the better
  choice when the catalog's long tail matters.
- **The shape of the space differs a lot.** Item2Vec and Gensim vectors crowd into a narrow cone,
  pointing in similar directions. Enhanced Item2Vec and two-tower spread out. This matters if
  you use the vectors for anything other than ranking neighbors.
- **Data shape matters as much as the model.**
  - When users mostly re-buy the same things, as in Online Retail, "show them what they bought
    before" beats every model. Read the "new" columns to see whether a model finds anything
    beyond that.
  - Without baskets, as in MovieLens and Amazon, the context window over a user's history is
    the setting that matters most. Larger windows helped Item2Vec there.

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
