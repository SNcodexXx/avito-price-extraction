"""Small additions to the ensemble, selected on the validation dialogs."""

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

QUALITY_MODEL = "CatBoost + RuBERT + похожие примеры"


def nearest_price_scores(data, vectors, training_rows, prediction_rows):
    """Use one labeled example per neighboring chat from the same category."""
    with threadpool_limits(limits=1):
        pca = PCA(n_components=128, svd_solver="randomized", random_state=427)
        pca.fit(vectors[training_rows])
        embeddings = normalize(pca.transform(vectors))
        scores = np.zeros(len(vectors), dtype=np.float32)
        suffix = data.categories[:, 3]
        notation = data.categories[:, 2]

        for vertical in ("Goods", "Services"):
            same_category = data.categories[:, 0] == vertical
            reference = np.flatnonzero(training_rows & same_category)
            queries = np.flatnonzero(prediction_rows & same_category)
            if not len(reference) or not len(queries):
                continue
            reference_vectors = embeddings[reference]
            reference_chats = data.chat_index[reference]
            labels = data.matches_target[reference]
            shortlist = min(64, len(reference))

            for start in range(0, len(queries), 128):
                rows = queries[start : start + 128]
                similarity = embeddings[rows] @ reference_vectors.T
                similarity += 0.045 * (suffix[rows, None] == suffix[None, reference])
                similarity += 0.025 * (
                    notation[rows, None] == notation[None, reference]
                )
                neighbors = np.argpartition(similarity, -shortlist, axis=1)[
                    :, -shortlist:
                ]
                for row, distances, nearby in zip(
                    rows, similarity, neighbors, strict=True
                ):
                    ranked = nearby[np.argsort(-distances[nearby], kind="stable")]
                    first_in_chat = np.unique(
                        reference_chats[ranked], return_index=True
                    )[1]
                    examples = ranked[np.sort(first_in_chat)[:22]]
                    weights = np.exp(
                        18 * (distances[examples] - distances[examples[0]])
                    )
                    scores[row] = np.average(labels[examples], weights=weights)
    return scores


def quality_scores(data, base_scores, vectors, training_rows, prediction_rows):
    nearest = nearest_price_scores(data, vectors, training_rows, prediction_rows)
    scores = base_scores.copy()
    vertical = data.categories[:, 0]
    with_neighbors = prediction_rows & np.isin(vertical, ["Goods", "Services"])
    scores[with_neighbors] = (
        0.90 * base_scores[with_neighbors] + 0.10 * nearest[with_neighbors]
    )

    # Repeating the same written price is a small positive signal in Realty.
    realty_rows = np.flatnonzero(prediction_rows & (vertical == "Realty"))
    price_groups = {}
    groups = np.array(
        [
            price_groups.setdefault(
                (data.chat_index[row], data.spans[row][-1]), len(price_groups)
            )
            for row in realty_rows
        ],
        dtype=int,
    )
    realty_scores = base_scores[realty_rows]
    repeated = np.bincount(groups, weights=realty_scores)[groups] - realty_scores
    scores[realty_rows] += 0.12 * (1 - realty_scores) * np.clip(repeated, 0, 0.75)
    return scores
