"""Train text models and combine their predictions with structured features."""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

CHAR_NGRAMS = {"analyzer": "char", "ngram_range": (2, 5)}
LONG_CHAR_NGRAMS = {"analyzer": "char", "ngram_range": (1, 6)}
WORD_NGRAMS = {"token_pattern": r"(?u)[\w#@]+|[^\s\w]", "ngram_range": (1, 3)}

# Each entry specifies the text view, label, vocabulary limit and regularization.
TEXT_MODELS = [
    (0, "span", CHAR_NGRAMS, 170_000, 6),
    (0, "span", WORD_NGRAMS, 90_000, 5),
    (1, "span", CHAR_NGRAMS, 150_000, 6),
    (2, "amount", CHAR_NGRAMS, 175_000, 8),
    (0, "amount", CHAR_NGRAMS, 155_000, 8),
    (3, "amount", CHAR_NGRAMS, 130_000, 5),
    (2, "amount", WORD_NGRAMS, 100_000, 6),
    (4, "chat", CHAR_NGRAMS, 120_000, 6),
    (5, "span", LONG_CHAR_NGRAMS, 100_000, 5),
    (6, "amount", CHAR_NGRAMS, 120_000, 5),
    (7, "span", LONG_CHAR_NGRAMS, 80_000, 5),
]


def training_units(data):
    """Map each candidate to its written span, underlying amount, and chat."""
    amount_keys = {}
    amount_index = np.asarray(
        [
            amount_keys.setdefault((chat, message, anchor), len(amount_keys))
            for chat, (message, anchor, _, _, _) in zip(data.chat_index, data.spans)
        ]
    )
    span_index = np.arange(len(data.spans))
    longest = np.full(len(amount_keys), -1)
    for index, amount in enumerate(amount_index):
        previous = longest[amount]
        if previous == -1 or len(data.spans[index][-1]) > len(data.spans[previous][-1]):
            longest[amount] = index

    last_in_chat = np.full(len(data.chats), -1)
    last_in_chat[data.chat_index] = span_index
    chat_rows = last_in_chat[last_in_chat >= 0]
    chat_lookup = np.full(len(data.chats), -1)
    chat_lookup[data.chat_index[chat_rows]] = np.arange(len(chat_rows))

    amount_labels = np.bincount(amount_index, weights=data.matches_target) > 0
    chat_labels = (
        np.bincount(
            data.chat_index, weights=data.matches_target, minlength=len(data.chats)
        )
        > 0
    )
    return {
        "span": (span_index, span_index, data.matches_target),
        "amount": (longest, amount_index, amount_labels),
        "chat": (
            chat_rows,
            chat_lookup[data.chat_index],
            chat_labels[data.chat_index[chat_rows]],
        ),
    }, amount_index


def text_scores(data, training_rows):
    """Train by chat folds so training candidates get out-of-fold predictions."""
    units, amount_index = training_units(data)
    training_chats = np.unique(data.chat_index[training_rows])
    folds = np.full(len(data.chats), -1)
    shuffled = np.random.default_rng(411).permutation(training_chats)
    folds[shuffled] = np.arange(len(shuffled)) % 5

    columns = []
    with threadpool_limits(limits=1):
        for view, unit, options, vocabulary_size, regularization in TEXT_MODELS:
            source_rows, candidate_to_unit, labels = units[unit]
            contexts = data.contexts[view]
            unique, inverse = np.unique(
                np.array([contexts[row] for row in source_rows], dtype=object),
                return_inverse=True,
            )
            vectorizer = TfidfVectorizer(
                sublinear_tf=True,
                min_df=3,
                dtype=np.float32,
                max_features=vocabulary_size,
                **options,
            )
            matrix = vectorizer.fit_transform(unique)[inverse]
            row_fold = folds[data.chat_index[source_rows]]
            scores = np.zeros(len(source_rows), dtype=np.float32)
            for fold in (0, 1, 2, 3, 4, -1):
                train = (row_fold >= 0) & (row_fold != fold)
                predict = row_fold == fold
                if not predict.any():
                    continue
                model = LogisticRegression(C=regularization, max_iter=200, tol=0.0003)
                model.fit(matrix[train], labels[train])
                scores[predict] = model.decision_function(matrix[predict])
            columns.append(scores[candidate_to_unit])
    return np.column_stack(columns), amount_index


def add_text_features(numeric, scores, chat_index, amount_index):
    """Describe how each text score compares with other candidates in the chat."""
    amount_counts = np.bincount(amount_index)
    amount_chat = np.empty(len(amount_counts), dtype=int)
    amount_chat[amount_index] = chat_index
    n_chats = chat_index.max() + 1
    comparison_columns = []

    for score in scores.T:
        best_amount = np.full(len(amount_counts), -np.inf)
        np.maximum.at(best_amount, amount_index, score)
        mean_amount = np.bincount(amount_index, weights=score) / amount_counts

        best_chat = np.full(n_chats, -np.inf)
        np.maximum.at(best_chat, chat_index, score)
        lower_amounts = best_amount < best_chat[amount_chat]
        second_chat = np.full(n_chats, -np.inf)
        np.maximum.at(
            second_chat, amount_chat[lower_amounts], best_amount[lower_amounts]
        )
        second = np.where(
            np.isfinite(second_chat[chat_index]), second_chat[chat_index], -14
        )
        chat_mass = np.bincount(
            amount_chat, weights=np.exp(np.clip(best_amount, -20, 15))
        )

        comparison_columns += [
            best_amount[amount_index] - score,
            mean_amount[amount_index] - score,
            best_chat[chat_index] - score,
            score - second,
            np.log(np.maximum(chat_mass[chat_index], 1e-10)) - score,
        ]
    return np.column_stack([numeric, scores, *comparison_columns]).astype(np.float32)


def fit_classic(data, features, training_rows, validation_rows=None, threads=2):
    """Average two CatBoost classifiers with and without categorical features."""
    frame = pd.DataFrame(features)
    for offset, category in enumerate(data.categories.T, start=features.shape[1]):
        frame[offset] = category
    category_columns = list(range(features.shape[1], frame.shape[1]))
    probabilities = []
    for depth, iterations, rate, regularization, use_categories in [
        (6, 1000, 0.060, 7, True),
        (7, 1100, 0.052, 7, False),
    ]:
        matrix = frame if use_categories else features
        fit_options = {"cat_features": category_columns} if use_categories else {}
        if validation_rows is not None:
            fit_options["eval_set"] = (
                matrix[validation_rows],
                data.matches_target[validation_rows],
            )
            fit_options["use_best_model"] = False
        model = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=rate,
            l2_leaf_reg=regularization,
            thread_count=threads,
            random_seed=233 + depth,
            allow_writing_files=False,
            max_ctr_complexity=1,
            eval_metric="Logloss",
            one_hot_max_size=12,
            verbose=False,
        )
        model.fit(
            matrix[training_rows], data.matches_target[training_rows], **fit_options
        )
        probabilities.append(model.predict_proba(matrix, thread_count=threads)[:, 1])
    return 0.65 * probabilities[0] + 0.35 * probabilities[1]
