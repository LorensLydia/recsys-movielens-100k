# MovieLens 100K: ranking recommendations

An offline recommendation benchmark with a per-user chronological split. It compares item popularity, item-to-item collaborative filtering, and truncated SVD. The goal is to rank movies a user is likely to rate positively, not to predict rating values.

## Data and evaluation

Data: [MovieLens 100K by GroupLens](https://grouplens.org/datasets/movielens/100k/), 100,000 ratings. The script downloads the archive on first run; raw data are not committed. Ratings of 4 or 5 are treated as positive feedback. For each user, the earliest 70% of ratings are training data, the next 15% validation, and the latest 15% test. Models are selected using validation NDCG@10. Test metrics are computed after refitting on train plus validation.

Seen movies are excluded from recommendations. Only movies observed in training are eligible. Metrics are macro-averaged over users with at least one eligible positive held-out movie. `Recall@10` measures recovered positives, `NDCG@10` rewards placing them higher, and catalog coverage measures the fraction of eligible movies shown in at least one top-10 list.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python recsys.py
python -m unittest -v
```

`results.json` contains the actual validation and test results from the last run. The benchmark has no online A/B test and MovieLens is not a marketplace dataset; offline ranking gains should not be presented as product impact.

### Results (chronological holdout)

| Model | Validation NDCG@10 | Test Recall@10 | Test NDCG@10 | Test catalog coverage@10 |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.0725 | 0.0748 | 0.0871 | 0.0486 |
| Item CF | **0.1437** | 0.1299 | **0.1411** | 0.1324 |
| SVD (64 factors) | 0.1290 | **0.1330** | 0.1325 | **0.2950** |

Item CF was selected by validation NDCG@10. Its test NDCG@10 is 0.1411 versus 0.0871 for the popularity baseline (about 62% relative improvement). SVD has slightly higher test Recall@10 and much higher catalog coverage. This illustrates the trade-off between ranking accuracy and catalog exposure.

## Methods

- **Popularity:** counts positive training ratings per movie.
- **Item CF:** cosine similarity of movie interaction vectors; aggregates scores from a user's positively rated movies.
- **SVD:** 64-component truncated SVD of the sparse positive interaction matrix.

## Limitations

The data contain explicit ratings, which are converted to implicit positives. Unrated movies are not verified negatives. This benchmark tests ranking quality under a chronological holdout; it does not estimate causal business impact or solve new-item cold start.
