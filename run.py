import argparse
import csv
import json
from pathlib import Path

from evaluate import apply_thresholds, best_candidates, evaluate, tune_thresholds
from model import load_candidates
from quality import QUALITY_MODEL, budget_reply_scores, quality_scores
from train import add_text_features, fit_classic, text_scores

SPLITS = ("train", "val", "test")


def data_paths(directory):
    paths = {split: directory / f"{split}.csv" for split in SPLITS}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return paths


def fit_scores(
    data, training_rows, validation_rows=None, vectors=None, threads=2, *, quality=False
):
    text, amount_index = text_scores(data, training_rows)
    features = add_text_features(data.numeric, text, data.chat_index, amount_index)
    classic = fit_classic(data, features, training_rows, validation_rows, threads)
    scores = {"CatBoost": classic}
    if vectors is not None:
        from neural import fit_neural

        neural = fit_neural(
            vectors, features, data.matches_target, training_rows, threads
        )
        base = (classic + neural) / 2
        scores["CatBoost + RuBERT"] = base
        if quality:
            prediction_rows = (
                validation_rows
                if validation_rows is not None
                else data.rows_for("test")
            )
            scores[QUALITY_MODEL] = quality_scores(
                data, base, vectors, training_rows, prediction_rows
            )
    return scores


def dialogue_predictions(data, scores, split):
    fragments = [span[-1] for span in data.spans]
    dialogs = best_candidates(data.chats, data.chat_index, fragments, scores)
    return dialogs.loc[dialogs["split"] == split]


def write_submission(dialogs, thresholds, test_path, output_path):
    predicted = apply_thresholds(dialogs, thresholds).tolist()
    with test_path.open(encoding="utf-8", newline="") as file:
        test = list(csv.DictReader(file))
    ids = dialogs["chat_id"].tolist()
    if ids != [row["chat_id"] for row in test] or len(set(ids)) != len(ids):
        raise ValueError("Prediction IDs differ from test.csv")
    for price, row in zip(predicted, test, strict=True):
        if price == "NONE":
            continue
        if (
            not price
            or price.strip() != price
            or not any(
                not message["side"] and price in message["text"]
                for message in json.loads(row["payload"])
            )
        ):
            raise ValueError("A predicted price is missing from the buyer's messages")
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("chat_id", "target_price"))
        writer.writerows(zip(ids, predicted))
    print(f"{output_path}: {len(predicted):,} предсказаний")


def main():
    parser = argparse.ArgumentParser(
        description="Train on the task CSVs and write one prediction for each test chat."
    )
    parser.add_argument(
        "data_dir", type=Path, help="Directory with train.csv, val.csv and test.csv"
    )
    parser.add_argument(
        "--neural", action="store_true", help="Use RuBERT alongside CatBoost"
    )
    parser.add_argument(
        "--quality",
        action="store_true",
        help="Add the validated category-specific adjustments",
    )
    parser.add_argument(
        "--budget-reply",
        action="store_true",
        help="Include the Services budget-reply experiment",
    )
    parser.add_argument("--encoder", default="cointegrated/rubert-tiny2")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.budget_reply and not args.quality:
        parser.error("--budget-reply requires --quality")
    paths = data_paths(args.data_dir)
    data = load_candidates(paths)
    vectors = None
    if args.neural or args.quality:
        from neural import encode_candidates

        vectors = encode_candidates(data, args.encoder, args.threads)

    validation = fit_scores(
        data,
        data.rows_for("train"),
        data.rows_for("val"),
        vectors,
        args.threads,
        quality=args.quality,
    )
    model_name = "CatBoost" if vectors is None else "CatBoost + RuBERT"
    if args.quality:
        model_name = QUALITY_MODEL
    validation_scores = validation[model_name]
    if args.budget_reply:
        validation_scores = budget_reply_scores(
            data, validation_scores, "val", paths["val"]
        )
    dialogs = dialogue_predictions(data, validation_scores, "val")
    thresholds = tune_thresholds(dialogs)
    print(evaluate(dialogs, thresholds).to_string(index=False))

    final = fit_scores(
        data,
        data.rows_for("train", "val"),
        vectors=vectors,
        threads=args.threads,
        quality=args.quality,
    )
    test_scores = final[model_name]
    if args.budget_reply:
        test_scores = budget_reply_scores(data, test_scores, "test", paths["test"])
    dialogs = dialogue_predictions(data, test_scores, "test")
    write_submission(dialogs, thresholds, paths["test"], args.data_dir / "answer.csv")


if __name__ == "__main__":
    main()
