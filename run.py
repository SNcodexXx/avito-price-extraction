import argparse
import json
import re
from collections import Counter
from math import log10
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from catboost import CatBoostClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from torch import nn

# %% 1. Суммы в сообщениях
HORIZONTAL_SPACE = r"[ \t\u00a0\u202f]"
NUMBER_PATTERN = rf"\d+(?:(?:{HORIZONTAL_SPACE}+|[.:,’\x27]{HORIZONTAL_SPACE}*)\d{{3}}(?!\d))*(?:[,.]\d+)?"
DIGIT_AMOUNT = re.compile(rf"(?<!\d){NUMBER_PATTERN}")
NUMBER_WORDS = (
    r"(?:од(?:ин|на|ну|ной|ного)|дв[аеух]|тр[иёе]х|три|четыр[ее]х|четыре|пят[ьи]|шест[ьи]|сем[ьи]|"
    r"восем[ьи]|девят[ьи]|десят[ьи]|(?:один|две|три|четыр|пят|шест|сем|восем|девят)надцать|двадцать|"
    r"тридцать|сорок|пят(?:ьдесят|десят)|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двест[и]|"
    r"двестиписят|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тр[её]хсот|"
    r"полтор[аы]|сот(?:ню|ку|очку)|полтинник|десятк[ау]|ты[сщ][ауиёе]?|тысяч[аиу]?|лям(?:а|ов|он)?|"
    r"лимон(?:а|ов)?|мил[ьл]?ион(?:а|ов)?|полмиллиона|единичку|пят[её]рку|пару|пол)"
)
WORD_AMOUNT = re.compile(rf"(?<!\w){NUMBER_WORDS}(?!\w)", re.IGNORECASE)
CURRENCY = r"(?:руб(?:л(?:ей|я|ль|ём|е)?)?|р[эp]?|₽|€|\$|у\.? ?е\.?|доллар(?:ов|а)?|дирхам)"
SCALE = (
    r"(?:т(?:ы(?:сяч[аиуе]?|сч?|щ[аи]?|ч|м)?|ич|сч|иш|ч|р|ок|ыр)?|тис(?:ич)?|тисяч|тысяч|"
    r"м(?:лн?|ил(?:лион(?:а|ов)?|ион(?:а|ов)?)?|л\.н|иль)?|лям(?:а|ов)?|лимона?|"
    r"[кk]{1,2}|сот|штук|лур|ҳазор)"
)
PRICE_UNIT = re.compile(
    rf"{HORIZONTAL_SPACE}*\.?{HORIZONTAL_SPACE}*"
    rf"(?:{SCALE}(?![а-яa-zё])(?:\.?{HORIZONTAL_SPACE}*{CURRENCY}(?![а-яa-zё]))?|"
    rf"{CURRENCY}(?![а-яa-zё])|[oо]{{3}}{HORIZONTAL_SPACE}+рублей)",
    re.IGNORECASE,
)
SECOND_AMOUNT = re.compile(rf"{HORIZONTAL_SPACE}+{NUMBER_PATTERN}(?:{PRICE_UNIT.pattern})?", re.IGNORECASE)
PAYMENT_SUFFIX = re.compile(
    rf"(?:{HORIZONTAL_SPACE}*(?:/мес(?:яц)?|/час|/м2|/кг|[+]\s*(?:сч[её]тчики|коммуналка|ку))|"
    rf"{HORIZONTAL_SPACE}+(?:в (?:месяц|сутки)|за (?:квадрат|куб|человека)|"
    r"с (?:ку|ндс)|нал|максимум|потолок|ежемесячный))(?![а-яa-zё])",
    re.IGNORECASE,
)
RANGE_SEPARATOR = re.compile(rf"{HORIZONTAL_SPACE}*(?:[-−–—/]|до|или){HORIZONTAL_SPACE}*(?=\d)", re.IGNORECASE)
NON_PRICE_TEXT = re.compile(r"<[^<>\n]{1,95}>|\\u[0-9A-Fa-f]{4}|https?://\S+")
DIGIT_RUN = re.compile(r"\d+")


def normalize_text(text):
    text = NON_PRICE_TEXT.sub(" @ ", text.lower())
    return re.sub(r"\s+", " ", re.sub(r"\d+(?:[.,]\d+)*", " # ", text)).strip()


def find_price_spans(message):
    """Вернуть границы фрагмента, начало числа и код формата."""
    text = NON_PRICE_TEXT.sub(lambda match: " " * len(match[0]), message)
    spans = {}

    def save_span(start, end, number_start, form):
        if 0 < end - start < 72 and message[start:end].strip() == message[start:end]:
            spans.setdefault((start, end), (number_start, form))

    def add_price_variants(start, end, number_start, form):
        save_span(start, end, number_start, form)
        if message[end:end + 1] == ".":
            save_span(start, end + 1, number_start, form)
        unit = PRICE_UNIT.match(text, end)
        last = end
        if unit:
            for word in re.finditer(r"[A-Za-zА-Яа-яЁё]+|[₽€$]", text[end:unit.end()]):
                stop = end + word.end()
                if stop < unit.end() and text[stop:stop + 1].isalpha():
                    continue
                save_span(start, stop, number_start, form)
                last = stop
                if text[stop:stop + 1] == ".":
                    save_span(start, stop + 1, number_start, form)
            scale = text[end:unit.end()].strip(" .").lower()
            if scale in {"млн", "м", "мил", "тыс", "тысяч", "мл", "лям", "л", "миллион"}:
                rest = SECOND_AMOUNT.match(text, unit.end())
                if rest:
                    save_span(start, rest.end(), number_start, form + 2)

        for stop in (end, last):
            tail = PAYMENT_SUFFIX.match(text, stop)
            if tail:
                save_span(start, tail.end(), number_start, form + 2)
        return last

    for match in DIGIT_AMOUNT.finditer(text):
        start, end = match.span()
        chunks = list(DIGIT_RUN.finditer(match[0]))
        starts = [start] + [
            start + part.start() for part in chunks[1:]
            if match[0][part.start() - 1] in " \t\u00a0\u202f"
        ]
        for first in starts:
            stop = add_price_variants(first, end, start, 0)
            for part in chunks[:-1]:
                boundary = start + part.end()
                if boundary > first and (
                    text[boundary].isspace() or (text[boundary] in ".,:" and len(chunks) > 2)
                ):
                    add_price_variants(first, boundary, start, 1)
        separator = RANGE_SEPARATOR.match(text, stop)
        upper = DIGIT_AMOUNT.match(text, separator.end()) if separator else None
        if upper:
            save_span(start, upper.end(), start, 3)
            unit = PRICE_UNIT.match(text, upper.end())
            if unit:
                save_span(start, unit.end(), start, 3)

    for match in WORD_AMOUNT.finditer(text):
        start, end = match.span()
        for word_index in range(5):
            stop = add_price_variants(start, end, start, 5)
            if stop > end and ("миллион" in text[start:end].lower() or "тысяч" in text[start:stop].lower()):
                end = stop
            gap = re.match(rf"{HORIZONTAL_SPACE}+", text[end:])
            if not gap:
                break
            next_pos = end + gap.end()
            next_word = WORD_AMOUNT.match(text, next_pos)
            if next_word:
                end = next_word.end()
                continue
            if word_index == 0 and re.match(r"мил|лям|тыс|лимон", text[start:end], re.IGNORECASE):
                number = re.match(rf"(?:за{HORIZONTAL_SPACE}+)?{NUMBER_PATTERN}", text[next_pos:])
                if number:
                    add_price_variants(start, next_pos + number.end(), start, 7)
            break
    return [(start, end, *spans[start, end]) for start, end in sorted(spans)]


def parse_price(fragment):
    fragment = fragment.lower()
    match = re.search(NUMBER_PATTERN, fragment)
    is_word = WORD_AMOUNT.match(fragment)
    if not match:
        if is_word:
            for pattern, amount, unit in [(r"мил|лям|лимон|миль|полмил", 1e6, 2),
                                          (r"тыс|тыщ|сотк|десятк|полтин", 1e3, 1)]:
                if re.match(pattern, fragment):
                    return amount, unit, 0
        return 0, 0, 0

    digits = re.sub(r"\s+", "", match[0])
    parts = re.split(r"[.,]", digits)
    separator = "." if len(parts) == 2 and len(parts[-1]) != 3 else ""
    digits = separator.join(parts)
    try:
        value = float(digits)
    except ValueError:
        value = float(DIGIT_RUN.search(digits)[0])

    unit = fragment[match.end():].strip(" .")
    kind = 0
    if re.match(r"(?:м(?:л|ил|[. ])|лям|лимон|м\b|кк)", unit) or (
        is_word and re.match(r"мил|лям|лимон", fragment)
    ):
        kind = 2
    elif re.match(r"(?:т|к\b|k\b)", unit):
        kind = 1
    elif re.match(r"(?:р|₽|\$|€)", unit):
        kind = 3
    return min(value, 1e15) * (1, 1000, 1e6, 1)[kind], kind, value


# %% 2. Признаки кандидатов
VERTICALS = ("Goods", "Transport", "Realty", "Services")
WORD_TOKEN = re.compile(r"[а-яa-zё]{2,}", re.IGNORECASE)


def candidates_from_chat(messages, vertical):
    messages_text = [message["text"] or "" for message in messages]
    buyer_turns = [i for i, message in enumerate(messages) if not message["side"]]
    seller_turns = [i for i, message in enumerate(messages) if message["side"]]
    spans_by_turn = {i: find_price_spans(messages_text[i]) for i in buyer_turns}

    candidates = []
    variants_by_amount = {}
    for turn in buyer_turns:
        for start, end, number_start, form in spans_by_turn[turn]:
            value = parse_price(messages_text[turn][start:end])
            candidates.append((turn, start, end, number_start, form, value))
            variants_by_amount.setdefault((turn, number_start), []).append((start, end, value))

    amount_order = {key: position for position, key in enumerate(sorted(variants_by_amount))}
    fragment_counts = Counter(messages_text[turn][start:end].lower()
                              for turn, start, end, *_ in candidates)
    unique_amounts = {(turn, number_start, value[2])
                      for turn, _, _, number_start, _, value in candidates}
    number_counts = Counter(number for _, _, number in unique_amounts)
    buyer_order = {turn: position for position, turn in enumerate(buyer_turns)}

    for turn, start, end, number_start, form, (amount, unit, number) in candidates:
        message = messages_text[turn]
        price = message[start:end]
        before, after = message[:start], message[end:]
        left, right = normalize_text(before), normalize_text(after)
        price_shape = re.sub(r"\d", "9", price.lower())
        short_shape = re.sub(r"\d+", "9", price.lower())
        number_match = re.search(NUMBER_PATTERN, price)
        suffix = price[number_match.end():].lower().strip() if number_match else ""
        price_word = re.search(r"[а-яa-zё]+", price, re.IGNORECASE)
        left_words = WORD_TOKEN.findall(left[-50:])
        right_words = WORD_TOKEN.findall(right[:50])

        previous_seller = max((i for i in seller_turns if i < turn), default=-1)
        next_seller = min((i for i in seller_turns if i > turn), default=-1)
        buyer_position = buyer_order[turn]
        seller_before = normalize_text(messages_text[previous_seller])[:240] if previous_seller >= 0 else ""
        seller_after = normalize_text(messages_text[next_seller])[:240] if next_seller >= 0 else ""
        buyer_before = normalize_text(messages_text[buyer_turns[buyer_position - 1]])[:220] if buyer_position else ""
        buyer_after = ""
        if buyer_position + 1 < len(buyer_turns):
            buyer_after = normalize_text(messages_text[buyer_turns[buyer_position + 1]])[:220]

        amount_key = (turn, number_start)
        variants = variants_by_amount[amount_key]
        same_start = [(stop, value) for first, stop, value in variants if first == start]
        other_groups = [group for key, group in variants_by_amount.items() if key != amount_key]
        other_amounts = [value for group in other_groups for _, _, value in group]
        after_range = bool(re.search(r"(?:-|−|–|—|/|\bдо|\bили)\s*$", before)) and bool(
            re.search(r"\d+[\s–—−\-/]*\s*$", before)
            or re.search(r"\d\s*(?:к|т|тыс\.?|млн)?\s+до\s*$", before, re.IGNORECASE)
        )
        before_range = bool(RANGE_SEPARATOR.match(after) or RANGE_SEPARATOR.match(message[variants[-1][1]:]))
        log_price = log10(abs(amount) + 1)
        log_number = log10(abs(number) + 1)
        longest_amount = max(value[0] for _, value in same_start)
        max_other_amount = max((value[0] for value in other_amounts), default=0)
        max_other_number = max((value[2] for value in other_amounts), default=0)
        higher_prices = sum(
            any(value[0] > max(0, amount) for _, _, value in group) for group in other_groups
        )

        numbers = [
            # Положение в диалоге и формат цены.
            VERTICALS.index(vertical), len(messages), len(buyer_turns), len(seller_turns),
            len(message), len(left), len(right), turn, turn / max(1, len(messages) - 1),
            buyer_position, len(buyer_turns) - buyer_position - 1, len(price),
            start / len(message), end / len(message), *(price.count(mark) for mark in " .,"),
            len(suffix), sum(c.isdigit() for c in price), price.endswith("."), price[-1].isalpha(),
            price.isupper(), unit, form, log_price, log_number,
            *(number % step == 0 for step in (100, 10, 5, 1)), amount % 1000 == 0,
            after_range, before_range, not after.strip(), not before.strip(),
            len(WORD_TOKEN.findall(left)), len(WORD_TOKEN.findall(right)),
            sum(c.isdigit() for c in before[-100:]), sum(c.isdigit() for c in after[:100]),
            # Другие варианты этой суммы и остальные числа в чате.
            len(candidates), len(variants_by_amount), amount_order[amount_key],
            len(variants_by_amount) - amount_order[amount_key] - 1, len(spans_by_turn[turn]),
            len({span[2] for span in spans_by_turn[turn]}), len(variants),
            fragment_counts[price.lower()], number_counts[number],
            end == max(stop for _, stop, _ in variants), start == min(first for first, _, _ in variants),
            sum(stop > end for stop, _ in same_start), log10(abs(longest_amount) + 1) - log_price,
            log10(abs(max_other_amount) + 1) - log_price, log10(abs(max_other_number) + 1) - log_number,
            higher_prices,
            # Ближайшие реплики.
            previous_seller >= 0, next_seller >= 0,
            turn - previous_seller if previous_seller >= 0 else -1,
            next_seller - turn if next_seller >= 0 else -1,
            len(seller_before), len(seller_after), len(buyer_before), len(buyer_after), next_seller == turn + 1,
            "<VOICE>" in message, "подробности" in message.lower(),
            len(WORD_TOKEN.findall(seller_before)), len(WORD_TOKEN.findall(seller_after)),
        ]
        categories = [
            vertical, price_shape, short_shape, suffix, price_word[0].lower() if price_word else "",
            left_words[-1] if left_words else "", right_words[0] if right_words else "",
            left[-1:] or "_", right[:1] or "_", "#" if price[-1].isdigit() else price[-1],
            str(int(number))[-2:] if number < 1e15 else "_",
        ]
        candidate = {
            "turn": turn,
            "number_start": number_start,
            "price": price,
            "vertical": vertical,
            "message_context": f"{left[-180:]} __price__ {right[:180]}",
            "chat_context": f" {seller_before} __buyer__ {left[-100:]} __price__ {right[:150]} __seller__ {seller_after} ",
            "price_context": f"{left[-26:]} | {price_shape} | {right[:27]}",
            "short_context": f"{price_shape} | {left[-12:]} | {normalize_text(after[:24])}",
        }
        yield candidate, numbers, categories


# %% 3. Оценки по тексту
CHAR = {"analyzer": "char", "ngram_range": (2, 5)}
WORD = {"token_pattern": r"(?u)[\w#@]+|[^\s\w]", "ngram_range": (1, 3)}
FORMAT = {"analyzer": "char", "ngram_range": (1, 6)}
TEXT_MODELS = [
    ("message_context", "fragment", CHAR, 170_000, 6),
    ("message_context", "fragment", WORD, 90_000, 5),
    ("chat_context", "amount", CHAR, 175_000, 8),
    ("chat_context", "amount", WORD, 100_000, 6),
    ("price_context", "fragment", FORMAT, 100_000, 5),
    ("short_context", "fragment", FORMAT, 80_000, 5),
]


def text_scores(candidates, train):
    # «12» и «12 тыс» в одном месте считаем вариантами одной суммы.
    grouped_amounts = candidates.groupby(["chat_row", "turn", "number_start"], sort=False)
    amount_ids = grouped_amounts.ngroup().to_numpy()
    price_lengths = candidates["price"].str.len()
    longest_rows = price_lengths.groupby(amount_ids, sort=False).idxmax().to_numpy()
    labels = candidates["is_target"].to_numpy(dtype=np.int8)
    amount_labels = np.bincount(amount_ids, weights=labels) > 0
    chat_rows = candidates["chat_row"].to_numpy()
    num_chats = chat_rows.max() + 1

    # Все реплики одного чата попадают в один фолд.
    chat_folds = np.full(num_chats, -1)
    training_chats = np.random.default_rng(411).permutation(np.unique(chat_rows[train]))
    chat_folds[training_chats] = np.arange(len(training_chats)) % 5

    score_columns = []
    for context_column, level, options, vocabulary, regularization in TEXT_MODELS:
        by_amount = level == "amount"
        model_rows = longest_rows if by_amount else np.arange(len(candidates))
        model_labels = amount_labels if by_amount else labels
        contexts = candidates.loc[model_rows, context_column].to_numpy(dtype=object)
        unique_contexts, context_ids = np.unique(contexts, return_inverse=True)
        vectorizer = TfidfVectorizer(
            sublinear_tf=True, min_df=3, dtype=np.float32, max_features=vocabulary, **options
        )
        text_matrix = vectorizer.fit_transform(unique_contexts)[context_ids]
        folds = chat_folds[chat_rows[model_rows]]
        scores = np.zeros(len(model_rows), dtype=np.float32)
        # Для чатов вне обучения (фолд -1) модель видит все обучающие чаты.
        for fold in (0, 1, 2, 3, 4, -1):
            fit_rows = (folds >= 0) & (folds != fold)
            predict_rows = folds == fold
            if predict_rows.any():
                model = LogisticRegression(C=regularization, max_iter=200, tol=.0003)
                model.fit(text_matrix[fit_rows], model_labels[fit_rows])
                scores[predict_rows] = model.decision_function(text_matrix[predict_rows])
        score_columns.append(scores[amount_ids] if by_amount else scores)

    # Сравниваем оценку фрагмента с другими вариантами суммы и с остальным чатом.
    comparisons = []
    amount_counts = np.bincount(amount_ids)
    chat_by_amount = chat_rows[longest_rows]
    for scores in score_columns:
        best_amount = np.full(len(longest_rows), -np.inf)
        best_chat = np.full(num_chats, -np.inf)
        np.maximum.at(best_amount, amount_ids, scores)
        np.maximum.at(best_chat, chat_rows, scores)
        mean_amount = np.bincount(amount_ids, weights=scores) / amount_counts
        below_best = best_amount < best_chat[chat_by_amount]
        second_best = np.full(num_chats, -np.inf)
        np.maximum.at(second_best, chat_by_amount[below_best], best_amount[below_best])
        second_best[~np.isfinite(second_best)] = -14
        chat_total = np.bincount(chat_by_amount, weights=np.exp(np.clip(best_amount, -20, 15)))
        comparisons.extend([
            best_amount[amount_ids] - scores, mean_amount[amount_ids] - scores,
            best_chat[chat_rows] - scores, scores - second_best[chat_rows],
            np.log(np.maximum(chat_total[chat_rows], 1e-10)) - scores,
        ])
    return score_columns + comparisons


# %% 4. RuBERT

def bert_vectors(candidates, model_name, device):
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    bert = AutoModel.from_pretrained(model_name, add_pooling_layer=False).to(device).eval()
    category_words = ["товар", "транспорт", "недвижимость", "услуги"]
    category_tokens = dict(zip(VERTICALS, tokenizer(category_words, add_special_tokens=False).input_ids))

    contexts = []
    for message, replies, price in zip(candidates.message_context, candidates.chat_context, candidates.price):
        left, _, right = message.partition("__price__")
        seller_before, _, replies = replies.partition("__buyer__")
        _, _, seller_after = replies.rpartition("__seller__")
        price_shape = "".join("#" if char.isdigit() else char for char in price.lower())
        contexts.append((left[-100:], right[:100], seller_before[:66], seller_after[:66], price_shape))

    token_columns = [
        tokenizer(list(texts), add_special_tokens=False, verbose=False).input_ids
        for texts in zip(*contexts)
    ]
    cls, sep, mask = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.mask_token_id
    sequence_ids, mask_positions, candidate_ids = {}, [], []
    for vertical, (left, right, seller_before, seller_after, price_shape) in zip(candidates.vertical, zip(*token_columns)):
        prefix = [cls] + category_tokens[vertical] + seller_before[:7] + [sep] + left[-13:]
        sequence = tuple(prefix + [mask] + price_shape[:7] + right[:13] + [sep] + seller_after[:8] + [sep])
        if sequence not in sequence_ids:
            sequence_ids[sequence] = len(sequence_ids)
            mask_positions.append(len(prefix))
        candidate_ids.append(sequence_ids[sequence])

    sequences = list(sequence_ids)
    embeddings = np.zeros((len(sequences), 2 * bert.config.hidden_size), dtype=np.float32)
    order = np.argsort(list(map(len, sequences)), kind="stable")
    batch_size = 192 if device.type == "cuda" else 96
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            inputs = tokenizer.pad(
                {"input_ids": [list(sequences[row]) for row in rows]},
                padding=True, return_tensors="pt",
            ).to(device)
            hidden = bert(**inputs).last_hidden_state
            positions = torch.tensor([mask_positions[row] for row in rows], device=device)
            price_vectors = hidden[torch.arange(len(rows), device=device), positions]
            embeddings[rows] = torch.cat((price_vectors, hidden[:, 0]), dim=1).cpu().numpy()
    return embeddings[candidate_ids]


# %% 5. Обучение и предсказания

def predict_scores(candidates, number_features, categories, embeddings, train, threads, device):
    labels = candidates["is_target"].to_numpy(dtype=np.int8)
    with threadpool_limits(limits=1):
        text_columns = text_scores(candidates, train)
    features = np.column_stack([number_features, *text_columns]).astype(np.float32)

    catboost_data = pd.concat([pd.DataFrame(features), categories], axis=1, ignore_index=True)
    categorical_columns = list(range(features.shape[1], catboost_data.shape[1]))
    catboost = CatBoostClassifier(
        iterations=1000, depth=6, learning_rate=.060, l2_leaf_reg=7,
        thread_count=threads, random_seed=239, allow_writing_files=False,
        one_hot_max_size=12, max_ctr_complexity=1, verbose=False,
    )
    catboost.fit(catboost_data[train], labels[train], cat_features=categorical_columns)
    catboost_scores = catboost.predict_proba(catboost_data, thread_count=threads)[:, 1]

    neural_features = np.column_stack((embeddings, features))
    scaler = StandardScaler().fit(neural_features[train])
    scaled = scaler.transform(neural_features).clip(-8, 8)
    inputs = torch.as_tensor(scaled, dtype=torch.float32, device=device)
    targets = torch.as_tensor(labels.astype(np.float32), device=device)
    training_rows = np.flatnonzero(train)
    batch_count = (len(training_rows) + 255) // 256

    seed_scores = []
    for seed in (261, 433):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = nn.Sequential(
            nn.Dropout(.10), nn.Linear(inputs.shape[1], 192),
            nn.LayerNorm(192), nn.GELU(), nn.Dropout(.30),
            nn.Linear(192, 64), nn.GELU(), nn.Dropout(.20), nn.Linear(64, 1),
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.025)
        loss_fn = nn.BCEWithLogitsLoss()
        epoch_scores = []
        for epoch in range(12):
            model.train()
            for batch in np.array_split(rng.permutation(training_rows), batch_count):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(inputs[batch]).squeeze(1), targets[batch])
                loss.backward()
                optimizer.step()
            if epoch in (5, 8, 11):
                model.eval()
                with torch.inference_mode():
                    probabilities = torch.cat([model(x).squeeze(1).sigmoid() for x in inputs.split(1024)])
                    epoch_scores.append(probabilities.cpu().numpy())
        seed_scores.append(np.mean(epoch_scores, axis=0))

    return (catboost_scores + np.mean(seed_scores, axis=0)) / 2


# %% 6. Загрузка данных, проверка и сохранение ответа

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--encoder", default="cointegrated/rubert-tiny2")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    tables = []
    for split in ("train", "val", "test"):
        table = pd.read_csv(args.data_dir / f"{split}.csv", dtype=str, keep_default_na=False)
        table["split"] = split
        tables.append(table)
    chats = pd.concat(tables, ignore_index=True)

    rows, number_features, category_features = [], [], []
    for chat in chats.itertuples():
        for row, numbers, categories in candidates_from_chat(json.loads(chat.payload), chat.vertical):
            row["chat_row"] = chat.Index
            row["split"] = chat.split
            row["is_target"] = row["price"] == chat.target
            rows.append(row)
            number_features.append(numbers)
            category_features.append(categories)
    candidates = pd.DataFrame(rows)
    number_features = np.array(number_features, dtype=np.float32)
    category_features = pd.DataFrame(category_features)

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    embeddings = bert_vectors(candidates, args.encoder, device)
    thresholds = {}

    for split, training_splits in (("val", ["train"]), ("test", ["train", "val"])):
        print(f"Считаем предсказания для {split}.csv", flush=True)
        train = candidates["split"].isin(training_splits).to_numpy()
        candidates["score"] = predict_scores(
            candidates, number_features, category_features, embeddings, train, args.threads, device
        )
        best_prices = (
            candidates.loc[candidates.split == split, ["chat_row", "price", "score"]]
            .sort_values("score", kind="stable")
            .drop_duplicates("chat_row", keep="last")
            .set_index("chat_row")
        )
        results = chats.loc[chats.split == split, ["chat_id", "vertical", "target"]].join(best_prices)
        results = results.fillna({"price": "NONE", "score": -np.inf})

        if split == "val":
            grid = np.round(np.arange(.08, .751, .01), 2)
            f1_by_category = []
            for vertical in VERTICALS:
                group = results[results.vertical == vertical]
                keep = group.score.to_numpy()[None, :] >= grid[:, None]
                has_price = group.target != "NONE"
                correct = (has_price & (group.price == group.target)).to_numpy()
                f1 = 2 * (keep & correct).sum(axis=1) / np.maximum(1, has_price.sum() + keep.sum(axis=1))
                # Учитываем качество на соседних порогах.
                neighbours = np.array([f1[max(0, i - 3):i + 4].mean() for i in range(len(grid))])
                stable_f1 = .60 * f1 + .40 * neighbours
                best = max(range(len(grid)), key=lambda i: (stable_f1[i], f1[i], -abs(grid[i] - .35)))
                thresholds[vertical] = grid[best]
                f1_by_category.append(f1[best])
                print(f"{vertical}: {f1[best]:.5f}")
            print(f"Макро-F1: {np.mean(f1_by_category):.5f}")
        else:
            results["target_price"] = results.price.where(results.score >= results.vertical.map(thresholds), "NONE")
            if results.chat_id.duplicated().any():
                raise ValueError("В test.csv есть повторяющиеся chat_id")
            output = args.data_dir / "answer.csv"
            results[["chat_id", "target_price"]].to_csv(output, index=False, encoding="utf-8")
            print(f"{output}: {len(results)} строк")


if __name__ == "__main__":
    main()
