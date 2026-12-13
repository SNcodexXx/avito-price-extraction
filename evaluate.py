"""One prediction per chat, with the exact-match F1 used by the task."""

import numpy as np
import pandas as pd

from model import VERTICALS

NONE = "NONE"
THRESHOLDS = np.round(np.arange(0.08, 0.751, 0.01), 2)


def best_candidates(chats, chat_index, fragments, scores):
    candidates = pd.DataFrame(
        {"chat": chat_index, "fragment": fragments, "score": scores}
    )
    best = candidates.sort_values("score", kind="stable").drop_duplicates(
        "chat", keep="last"
    )
    dialogs = pd.DataFrame(chats, columns=["split", "chat_id", "vertical", "target"])
    dialogs = dialogs.join(best.set_index("chat"))
    dialogs["fragment"] = dialogs["fragment"].fillna(NONE)
    dialogs["score"] = dialogs["score"].fillna(-np.inf)
    return dialogs


def apply_thresholds(dialogs, thresholds):
    cutoff = dialogs["vertical"].map(thresholds)
    return dialogs["fragment"].where(dialogs["score"] >= cutoff, NONE)


def exact_f1(target, predicted):
    predicted_price = predicted != NONE
    exact = int((predicted_price & (predicted == target)).sum())
    predicted_count = int(predicted_price.sum())
    true_count = int((target != NONE).sum())
    return (
        2 * exact / max(1, predicted_count + true_count),
        exact,
        predicted_count,
        true_count,
    )


def evaluate(dialogs, thresholds):
    predictions = apply_thresholds(dialogs, thresholds)
    rows = []
    for vertical in VERTICALS:
        selected = dialogs["vertical"] == vertical
        result = exact_f1(dialogs.loc[selected, "target"], predictions[selected])
        rows.append((vertical, *result, thresholds[vertical]))
    return pd.DataFrame(rows, columns=["vertical", "F1", "C", "P", "T", "threshold"])


def tune_thresholds(dialogs):
    """Pick a threshold per category, favoring a stable range of scores."""
    thresholds = {}
    for vertical in VERTICALS:
        group = dialogs.loc[dialogs["vertical"] == vertical]
        accept = group["score"].to_numpy()[None, :] >= THRESHOLDS[:, None]
        exact = (
            (group["fragment"] == group["target"]) & (group["target"] != NONE)
        ).to_numpy()
        true_count = (group["target"] != NONE).sum()
        scores = (
            2
            * (accept & exact).sum(axis=1)
            / np.maximum(1, true_count + accept.sum(axis=1))
        )
        nearby = [scores[max(0, i - 3) : i + 4].mean() for i in range(len(THRESHOLDS))]
        stable = 0.60 * scores + 0.40 * np.array(nearby)
        best = max(
            range(len(THRESHOLDS)),
            key=lambda i: (stable[i], scores[i], -abs(THRESHOLDS[i] - 0.35)),
        )
        thresholds[vertical] = float(THRESHOLDS[best])
    return thresholds


def summarize_errors(dialogs, candidates, thresholds):
    predictions = apply_thresholds(dialogs, thresholds)
    positive_chats = set(dialogs.index[dialogs["target"] != NONE])
    found_chats = (
        set(candidates.chat_index[candidates.matches_target == 1]) & positive_chats
    )
    errors = {
        "Лишняя цена": ((dialogs["target"] == NONE) & (predictions != NONE)).sum(),
        "Точный фрагмент не найден": len(positive_chats - found_chats),
        "Пропущена цена при наличии кандидата": (
            predictions.loc[list(found_chats)] == NONE
        ).sum(),
        "Выбран другой фрагмент": (
            (predictions.loc[list(found_chats)] != NONE)
            & (
                predictions.loc[list(found_chats)]
                != dialogs.loc[list(found_chats), "target"]
            )
        ).sum(),
    }
    print(f"Покрытие кандидатов: {len(found_chats):,}/{len(positive_chats):,}")
    return pd.Series(errors, name="диалогов")
