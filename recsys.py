"""Reproducible implicit-feedback ranking benchmark on MovieLens 100K."""

from __future__ import annotations

import io
import json
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import svds

DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
COLUMNS = ["user", "item", "rating", "timestamp"]


def load_ratings(data_dir: Path) -> pd.DataFrame:
    data_dir.mkdir(parents=True, exist_ok=True)
    archive = data_dir / "ml-100k.zip"
    if not archive.exists():
        urllib.request.urlretrieve(DATA_URL, archive)
    with zipfile.ZipFile(archive) as zf:
        with zf.open("ml-100k/u.data") as stream:
            frame = pd.read_csv(stream, sep="\t", names=COLUMNS)
    frame["user"] = frame["user"].astype(int) - 1
    frame["item"] = frame["item"].astype(int) - 1
    return frame


def temporal_split(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Put each user's earliest 70% in train, next 15% in val, last 15% in test."""
    ordered = frame.sort_values(["user", "timestamp", "item"], kind="mergesort").copy()
    position = ordered.groupby("user").cumcount()
    count = ordered.groupby("user")["user"].transform("size")
    train_end = np.floor(count * .70).astype(int)
    val_end = np.floor(count * .85).astype(int)
    train = ordered[position < train_end].copy()
    val = ordered[(position >= train_end) & (position < val_end)].copy()
    test = ordered[position >= val_end].copy()
    return train, val, test


def positive_matrix(frame: pd.DataFrame, users: int, items: int) -> sparse.csr_matrix:
    positive = frame[frame.rating >= 4]
    return sparse.csr_matrix(
        (np.ones(len(positive), dtype=np.float64), (positive.user, positive.item)),
        shape=(users, items),
    )


def score_models(history: pd.DataFrame, users: int, items: int) -> dict[str, np.ndarray]:
    matrix = positive_matrix(history, users, items)
    popularity = np.asarray(matrix.sum(axis=0)).ravel().astype(np.float32)
    popularity = np.broadcast_to(popularity, (users, items)).copy()

    # Cosine similarity between items, using only positive training interactions.
    similarity = (matrix.T @ matrix).toarray().astype(np.float32)
    norm = np.sqrt(np.diag(similarity)).astype(np.float32)
    denom = np.outer(norm, norm)
    similarity = np.divide(similarity, denom, out=np.zeros_like(similarity), where=denom > 0)
    np.fill_diagonal(similarity, 0)
    item_cf = np.asarray(matrix @ similarity, dtype=np.float32)

    rank = min(64, min(matrix.shape) - 1)
    user_embeddings, singular_values, item_embeddings = svds(
        matrix, k=rank, random_state=42
    )
    svd_scores = np.asarray(
        (user_embeddings * singular_values) @ item_embeddings, dtype=np.float64
    )
    if not np.isfinite(svd_scores).all():
        raise ValueError("SVD produced non-finite ranking scores")
    return {"popularity": popularity, "item_cf": item_cf, "svd_64": svd_scores}


def ranking_metrics(
    scores: np.ndarray,
    history: pd.DataFrame,
    target: pd.DataFrame,
    k: int = 10,
) -> dict[str, float | int]:
    """Macro-average Recall@K and NDCG@K over users with held-out positives."""
    users, items = scores.shape
    adjusted = scores.copy()
    adjusted[history.user.to_numpy(), history.item.to_numpy()] = -np.inf
    eligible_items = np.unique(history.item.to_numpy())
    unavailable = np.ones(items, dtype=bool)
    unavailable[eligible_items] = False
    adjusted[:, unavailable] = -np.inf

    positives = target[target.rating >= 4].groupby("user")["item"].apply(set)
    recalls, ndcgs, recommended = [], [], set()
    for user, truth in positives.items():
        truth = truth.intersection(eligible_items)
        if not truth:
            continue
        row = adjusted[int(user)]
        top = np.argsort(-row, kind="stable")[:k]
        hits = np.array([item in truth for item in top], dtype=np.float32)
        recalls.append(float(hits.sum() / len(truth)))
        discounts = 1 / np.log2(np.arange(2, k + 2))
        dcg = float((hits * discounts).sum())
        idcg = float(discounts[:min(len(truth), k)].sum())
        ndcgs.append(dcg / idcg)
        recommended.update(int(i) for i in top)
    return {
        "users_evaluated": len(recalls),
        "recall_at_10": round(float(np.mean(recalls)), 6),
        "ndcg_at_10": round(float(np.mean(ndcgs)), 6),
        "catalog_coverage_at_10": round(len(recommended) / len(eligible_items), 6),
    }


def run(data_dir: Path = Path("data")) -> dict:
    frame = load_ratings(data_dir)
    train, val, test = temporal_split(frame)
    users, items = int(frame.user.max()) + 1, int(frame.item.max()) + 1

    val_scores = score_models(train, users, items)
    validation = {name: ranking_metrics(score, train, val) for name, score in val_scores.items()}
    selected = max(validation, key=lambda name: validation[name]["ndcg_at_10"])

    train_val = pd.concat([train, val], ignore_index=True)
    test_scores = score_models(train_val, users, items)
    holdout = {name: ranking_metrics(score, train_val, test) for name, score in test_scores.items()}
    result = {
        "dataset": "MovieLens 100K",
        "n_ratings": len(frame),
        "n_users": users,
        "n_items": items,
        "split": {"train": len(train), "validation": len(val), "test": len(test)},
        "positive_rating_threshold": 4,
        "selection_metric": "validation NDCG@10",
        "selected_model": selected,
        "validation": validation,
        "test": holdout,
    }
    Path("results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, ensure_ascii=False))
