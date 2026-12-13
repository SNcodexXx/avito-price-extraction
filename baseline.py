"""Word TF-IDF baseline used as a point of comparison."""

import csv
import json
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from evaluate import best_candidates

AMOUNT = re.compile(
    r"(?<!\w)"
    r"(?:[0-9]{1,3}(?:[ \u00a0\u202f][0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?"
    r"(?:[ \u00a0\u202f]*(?:тысяч(?:а|и|у)?|тыс\.?|млн\.?|[кk])(?!\w))?"
    r"(?:[ \u00a0\u202f]*(?:₽|рублей|рубля|рубль|руб\.?|р\.?)(?!\w))?"
    r"(?!\w)",
    re.IGNORECASE,
)


def examples(path, split):
    chats, chat_index, fragments, contexts, labels = [], [], [], [], []
    with path.open(encoding="utf-8", newline="") as file:
        for index, row in enumerate(csv.DictReader(file)):
            target = row["target"]
            chats.append((split, row["chat_id"], row["vertical"], target))
            for message in json.loads(row["payload"]):
                if message["side"]:
                    continue
                text = message["text"]
                for match in AMOUNT.finditer(text):
                    fragment = match.group()
                    left = text[: match.start()].rstrip()
                    right = text[match.end() :].lstrip()
                    fragments.append(fragment)
                    contexts.append(f"{left} PRICE {right}".strip())
                    chat_index.append(index)
                    labels.append(int(fragment == target))
    return chats, chat_index, fragments, contexts, labels


def baseline_predictions(paths):
    _, _, _, train_text, train_labels = examples(paths["train"], "train")
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2),
        LogisticRegression(max_iter=1000),
    )
    model.fit(train_text, train_labels)
    chats, chat_index, fragments, val_text, _ = examples(paths["val"], "val")
    return best_candidates(
        chats, chat_index, fragments, model.predict_proba(val_text)[:, 1]
    )
