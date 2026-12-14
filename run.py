import argparse
import json
import re
from collections import Counter, defaultdict
from math import log10
from pathlib import Path
from types import SimpleNamespace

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
SCALE = r"(?:т(?:ы(?:сяч[аиуе]?|сч?|щ[аи]?|ч|м)?|ич|сч|иш|ч|р|ок|ыр)?|тис(?:ич)?|тисяч|тысяч|м(?:лн?|ил(?:лион(?:а|ов)?|ион(?:а|ов)?)?|л\.н|иль)?|лям(?:а|ов)?|лимона?|[кk]{1,2}|сот|штук|лур|ҳазор)"
PRICE_UNIT = re.compile(
    rf"{HORIZONTAL_SPACE}*\.?{HORIZONTAL_SPACE}*(?:{SCALE}(?![а-яa-zё])(?:\.?{HORIZONTAL_SPACE}*{CURRENCY}(?![а-яa-zё]))?|{CURRENCY}(?![а-яa-zё])|[oо]{{3}}{HORIZONTAL_SPACE}+рублей)",
    re.IGNORECASE,
)
SECOND_AMOUNT = re.compile(rf"{HORIZONTAL_SPACE}+{NUMBER_PATTERN}(?:{PRICE_UNIT.pattern})?", re.IGNORECASE)
PAYMENT_SUFFIX = re.compile(
    rf"(?:{HORIZONTAL_SPACE}*(?:/мес(?:яц)?|/час|/м2|/кг|[+]\s*(?:сч[её]тчики|коммуналка|ку))|{HORIZONTAL_SPACE}+(?:в (?:месяц|сутки)|за (?:квадрат|куб|человека)|с (?:ку|ндс)|нал|максимум|потолок|ежемесячный))(?![а-яa-zё])",
    re.IGNORECASE,
)
RANGE_SEPARATOR = re.compile(rf"{HORIZONTAL_SPACE}*(?:[-−–—/]|до|или){HORIZONTAL_SPACE}*(?=\d)", re.IGNORECASE)
NON_PRICE_TEXT = re.compile(r"<[^<>\n]{1,95}>|\\u[0-9A-Fa-f]{4}|https?://\S+")
DIGIT_RUN = re.compile(r"\d+")

def normalize(s):
    text = NON_PRICE_TEXT.sub(" @ ", s.lower())
    return re.sub(r"\s+", " ", re.sub(r"\d+(?:[.,]\d+)*", " # ", text)).strip()

def extract_spans(raw):
    text = NON_PRICE_TEXT.sub(lambda match: " " * len(match[0]), raw)
    spans = {}

    def add(start, end, anchor, kind):
        if 0 < end - start < 72 and raw[start:end].strip() == raw[start:end]:
            spans.setdefault((start, end), (anchor, kind))

    def variants(start, end, anchor, kind):
        add(start, end, anchor, kind)
        if raw[end:end + 1] == ".":
            add(start, end + 1, anchor, kind)
        unit = PRICE_UNIT.match(text, end)
        last = end
        if unit:
            for word in re.finditer(r"[A-Za-zА-Яа-яЁё]+|[₽€$]", text[end:unit.end()]):
                stop = end + word.end()
                if stop < unit.end() and text[stop:stop + 1].isalpha():
                    continue
                add(start, stop, anchor, kind)
                last = stop
                if text[stop:stop + 1] == ".":
                    add(start, stop + 1, anchor, kind)
            scale = text[end:unit.end()].strip(" .").lower()
            if scale in {"млн", "м", "мил", "тыс", "тысяч", "мл", "лям", "л", "миллион"}:
                rest = SECOND_AMOUNT.match(text, unit.end())
                if rest:
                    add(start, rest.end(), anchor, kind + 2)

        for stop in (end, last):
            tail = PAYMENT_SUFFIX.match(text, stop)
            if tail:
                add(start, tail.end(), anchor, kind + 2)
        return last

    for match in DIGIT_AMOUNT.finditer(text):
        start, end = match.span()
        chunks = list(DIGIT_RUN.finditer(match[0]))
        starts = [start] + [
            start + part.start() for part in chunks[1:]
            if match[0][part.start() - 1] in " \t\u00a0\u202f"
        ]
        for first in starts:
            stop = variants(first, end, start, 0)
            for part in chunks[:-1]:
                boundary = start + part.end()
                if boundary > first and (
                    text[boundary].isspace() or (text[boundary] in ".,:" and len(chunks) > 2)
                ):
                    variants(first, boundary, start, 1)
        separator = RANGE_SEPARATOR.match(text, stop)
        upper = DIGIT_AMOUNT.match(text, separator.end()) if separator else None
        if upper:
            add(start, upper.end(), start, 3)
            unit = PRICE_UNIT.match(text, upper.end())
            if unit:
                add(start, unit.end(), start, 3)

    for match in WORD_AMOUNT.finditer(text):
        start, end = match.span()
        for word_index in range(5):
            stop = variants(start, end, start, 5)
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
                    variants(start, next_pos + number.end(), start, 7)
            break
    return [(start, end, *spans[start, end]) for start, end in sorted(spans)]

def price_value(fragment):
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

def log_amount(amount):
    return log10(abs(amount) + 1)

# %% 2. Признаки кандидатов
VERTICALS = ("Goods", "Transport", "Realty", "Services")
WORD_TOKEN = re.compile(r"[а-яa-zё]{2,}", re.IGNORECASE)

def conversation_features(messages, vertical):
    texts = [m["text"] or "" for m in messages]
    buyers = [i for i, message in enumerate(messages) if not message["side"]]
    sellers = [i for i, message in enumerate(messages) if message["side"]]
    spans = {i: extract_spans(texts[i]) for i in buyers}
    groups = defaultdict(list)
    for i in buyers:
        for start, end, anchor, kind in spans[i]:
            groups[i, anchor].append((start, end, kind, price_value(texts[i][start:end])))
    order = {key: i for i, key in enumerate(sorted(groups))}
    candidates = [(i, anchor, *span) for (i, anchor), group in groups.items() for span in group]
    candidates.sort(key=lambda c: (c[0], c[2], c[3]))
    repeats = Counter(texts[i][start:end].lower() for i, _, start, end, *_ in candidates)
    unique_numbers = {(i, anchor, value[2]) for i, anchor, _, _, _, value in candidates}
    number_repeats = Counter(value for _, _, value in unique_numbers)
    buyer_order = {i: pos for pos, i in enumerate(buyers)}

    for i, anchor, start, end, kind, (amount, unit, value) in candidates:
        raw = texts[i]
        fragment = raw[start:end]
        before, after = raw[:start], raw[end:]
        left, right = normalize(before), normalize(after)
        shape = re.sub(r"\d", "9", fragment.lower())
        short_shape = re.sub(r"\d+", "9", fragment.lower())
        match = re.search(NUMBER_PATTERN, fragment)
        suffix = fragment[match.end():].lower().strip() if match else ""
        head = re.search(r"[а-яa-zё]+", fragment, re.IGNORECASE)
        left_words = WORD_TOKEN.findall(left[-50:])
        right_words = WORD_TOKEN.findall(right[:50])

        prev = max((j for j in sellers if j < i), default=-1)
        nxt = min((j for j in sellers if j > i), default=-1)
        pos = buyer_order[i]
        prev_s = normalize(texts[prev])[:240] if prev >= 0 else ""
        next_s = normalize(texts[nxt])[:240] if nxt >= 0 else ""
        prev_b = normalize(texts[buyers[pos - 1]])[:220] if pos else ""
        next_b = normalize(texts[buyers[pos + 1]])[:220] if pos + 1 < len(buyers) else ""

        key = (i, anchor)
        group = groups[key]
        same_start = [(stop, num) for first, stop, _, num in group if first == start]
        other_groups = [group for other, group in groups.items() if other != key]
        other_amounts = [num for group in other_groups for *_, num in group]
        after_range = bool(re.search(r"(?:-|−|–|—|/|\bдо|\bили)\s*$", before)) and bool(
            re.search(r"\d+[\s–—−\-/]*\s*$", before)
            or re.search(r"\d\s*(?:к|т|тыс\.?|млн)?\s+до\s*$", before, re.IGNORECASE)
        )
        before_range = bool(RANGE_SEPARATOR.match(after) or RANGE_SEPARATOR.match(raw[group[-1][1]:]))
        log_price, log_value = log_amount(amount), log_amount(value)
        numeric = [
            VERTICALS.index(vertical), len(texts), len(buyers), len(sellers),
            len(raw), len(left), len(right), i, i / max(1, len(texts) - 1),
            pos, len(buyers) - pos - 1, len(fragment), start / len(raw), end / len(raw),
            *(fragment.count(mark) for mark in " .,"), len(suffix),
            sum(c.isdigit() for c in fragment), fragment[-1] == ".", fragment[-1].isalpha(),
            fragment.isupper(), unit, kind, log_price, log_value,
            *(value % step == 0 for step in (100, 10, 5, 1)),
            amount % 1000 == 0, after_range, before_range,
            not after.strip(), not before.strip(), len(WORD_TOKEN.findall(left)),
            len(WORD_TOKEN.findall(right)), sum(c.isdigit() for c in before[-100:]),
            sum(c.isdigit() for c in after[:100]), len(candidates), len(groups),
            order[key], len(groups) - order[key] - 1, len(spans[i]),
            len({a for _, _, a, _ in spans[i]}), len(group), repeats[fragment.lower()],
            number_repeats[value], end == max(s[1] for s in group), start == min(s[0] for s in group),
            sum(stop > end for stop, _ in same_start),
            log_amount(max(num[0] for _, num in same_start)) - log_price,
            log_amount(max((num[0] for num in other_amounts), default=0)) - log_price,
            log_amount(max((num[2] for num in other_amounts), default=0)) - log_value,
            sum(any(num[0] > max(0, amount) for *_, num in group) for group in other_groups),
            prev >= 0, nxt >= 0, i - prev if prev >= 0 else -1, nxt - i if nxt >= 0 else -1,
            len(prev_s), len(next_s), len(prev_b), len(next_b), nxt == i + 1,
            "<VOICE>" in raw, "подробности" in raw.lower(),
            len(WORD_TOKEN.findall(prev_s)), len(WORD_TOKEN.findall(next_s))
        ]
        categories = [
            vertical, shape, short_shape, suffix, head[0].lower() if head else "",
            left_words[-1] if left_words else "", right_words[0] if right_words else "",
            left[-1:] or "_", right[:1] or "_",
            "#" if fragment[-1].isdigit() else fragment[-1],
            str(int(value))[-2:] if value < 1e15 else "_",
        ]
        contexts = [
            f"{left[-180:]} __price__ {right[:180]}",
            f" {prev_s} __buyer__ {left[-100:]} __price__ {right[:150]} __seller__ {next_s} ",
            f"{left[-26:]} | {shape} | {right[:27]}",
            f"{shape} | {left[-12:]} | {normalize(after[:24])}",
        ]
        yield (i, anchor, start, end, fragment), numeric, categories, contexts

def load_data(folder):
    chats, candidates = [], []
    for split in ("train", "val", "test"):
        frame = pd.read_csv(folder / f"{split}.csv", dtype=str, keep_default_na=False)
        for row in frame.itertuples(index=False):
            target = getattr(row, "target", None)
            chats.append((split, row.chat_id, row.vertical, target))
            for span, numbers, cats, text in conversation_features(json.loads(row.payload), row.vertical):
                candidates.append((len(chats) - 1, span, numbers, cats, text, span[-1] == target))
    indices, spans, numbers, cats, texts, labels = zip(*candidates)
    return SimpleNamespace(
        chats=chats, spans=spans, numeric=np.array(numbers, dtype=np.float32),
        categories=np.array(cats), contexts=list(zip(*texts)),
        chat_index=np.array(indices), matches_target=np.array(labels, dtype=np.int8),
    )


# %% 3. Оценки по тексту
CHAR = {"analyzer": "char", "ngram_range": (2, 5)}
WORD = {"token_pattern": r"(?u)[\w#@]+|[^\s\w]", "ngram_range": (1, 3)}
FORMAT = {"analyzer": "char", "ngram_range": (1, 6)}
TEXT_MODELS = [
    (0, False, CHAR, 170_000, 6), (0, False, WORD, 90_000, 5),
    (1, True, CHAR, 175_000, 8), (1, True, WORD, 100_000, 6),
    (2, False, FORMAT, 100_000, 5), (3, False, FORMAT, 80_000, 5),
]

def text_features(data, train):
    # У одной суммы могут быть разные границы, например «12» и «12 тыс».
    keys, longest = {}, {}
    anchors = []
    for row, (chat, span) in enumerate(zip(data.chat_index, data.spans)):
        anchor = keys.setdefault((chat, span[0], span[1]), len(keys))
        anchors.append(anchor)
        if anchor not in longest or len(span[-1]) > len(data.spans[longest[anchor]][-1]):
            longest[anchor] = row
    anchors = np.array(anchors)
    anchor_rows = np.array(list(longest.values()))
    anchor_labels = np.bincount(anchors, weights=data.matches_target) > 0
    # Делим по чатам, чтобы реплики одного диалога не попали в разные фолды.
    chat_folds = np.full(len(data.chats), -1)
    training_chats = np.random.default_rng(411).permutation(np.unique(data.chat_index[train]))
    chat_folds[training_chats] = np.arange(len(training_chats)) % 5

    columns = []
    for view, by_amount, options, vocabulary, regularization in TEXT_MODELS:
        source = anchor_rows if by_amount else np.arange(len(train))
        labels = anchor_labels if by_amount else data.matches_target
        contexts = np.array([data.contexts[view][row] for row in source], dtype=object)
        sentences, index = np.unique(contexts, return_inverse=True)
        vectorizer = TfidfVectorizer(
            sublinear_tf=True, min_df=3, dtype=np.float32, max_features=vocabulary, **options
        )
        matrix = vectorizer.fit_transform(sentences)[index]
        folds = chat_folds[data.chat_index[source]]
        scores = np.zeros(len(source), dtype=np.float32)
        for fold in (0, 1, 2, 3, 4, -1):
            take = (folds >= 0) & (folds != fold)
            predict = folds == fold
            if predict.any():
                lr = LogisticRegression(C=regularization, max_iter=200, tol=.0003)
                lr.fit(matrix[take], labels[take])
                scores[predict] = lr.decision_function(matrix[predict])
        columns.append(scores[anchors] if by_amount else scores)

    more_features = []
    anchor_count = np.bincount(anchors)
    anchor_chat = data.chat_index[anchor_rows]
    for scores in columns:
        best_anchor = np.full(len(anchor_rows), -np.inf)
        best_chat = np.full(len(data.chats), -np.inf)
        np.maximum.at(best_anchor, anchors, scores)
        np.maximum.at(best_chat, data.chat_index, scores)
        mean_anchor = np.bincount(anchors, weights=scores) / anchor_count
        other_anchors = best_anchor < best_chat[anchor_chat]
        second = np.full(len(data.chats), -np.inf)
        np.maximum.at(second, anchor_chat[other_anchors], best_anchor[other_anchors])
        second[~np.isfinite(second)] = -14
        mass = np.bincount(anchor_chat, weights=np.exp(np.clip(best_anchor, -20, 15)))
        more_features.extend([
            best_anchor[anchors] - scores, mean_anchor[anchors] - scores,
            best_chat[data.chat_index] - scores, scores - second[data.chat_index],
            np.log(np.maximum(mass[data.chat_index], 1e-10)) - scores
        ])
    return np.column_stack([data.numeric, *columns, *more_features]).astype(np.float32)


# %% 4. RuBERT
def encode_candidates(data, model_name, device):
    from transformers import AutoModel, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    encoder = AutoModel.from_pretrained(model_name, add_pooling_layer=False).to(device).eval()
    words = ["товар", "транспорт", "недвижимость", "услуги"]
    vertical_tokens = dict(zip(VERTICALS, tokenizer(words, add_special_tokens=False).input_ids))
    texts = []
    for local, replies, span in zip(*data.contexts[:2], data.spans):
        before, _, after = local.partition("__price__")
        seller, _, rest = replies.partition("__buyer__")
        _, _, next_seller = rest.rpartition("__seller__")
        shape = "".join("#" if char.isdigit() else char for char in span[-1].lower())
        texts.append((before[-100:], after[:100], seller[:66], next_seller[:66], shape))

    tokens = [tokenizer(list(col), add_special_tokens=False, verbose=False).input_ids
              for col in zip(*texts)]
    cls, sep, mask = tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.mask_token_id
    sequences, positions, indices, lookup = [], [], [], {}
    for category, (before, after, prev, nxt, shape) in zip(data.categories[:, 0], zip(*tokens)):
        prefix = [cls] + vertical_tokens[category] + prev[:7] + [sep] + before[-13:]
        sequence = tuple(prefix + [mask] + shape[:7] + after[:13] + [sep] + nxt[:8] + [sep])
        index = lookup.setdefault(sequence, len(sequences))
        if index == len(sequences):
            sequences.append(sequence)
            positions.append(len(prefix))
        indices.append(index)

    vectors = np.zeros((len(sequences), 2 * encoder.config.hidden_size), dtype=np.float32)
    order = np.argsort(list(map(len, sequences)), kind="stable")
    batch_size = 192 if device.type == "cuda" else 96
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            inputs = tokenizer.pad(
                {"input_ids": [list(sequences[i]) for i in rows]},
                padding=True, return_tensors="pt",
            ).to(device)
            states = encoder(**inputs).last_hidden_state
            mask_positions = torch.tensor([positions[i] for i in rows], device=device)
            masked = states[torch.arange(len(rows), device=device), mask_positions]
            vectors[rows] = torch.cat((masked, states[:, 0]), dim=1).cpu().numpy()
    return vectors[np.asarray(indices)]

def fit_neural(vectors, features, labels, train_mask, device):
    matrix = np.column_stack((vectors, features))
    scaled = StandardScaler().fit(matrix[train_mask]).transform(matrix).clip(-8, 8)
    inputs = torch.as_tensor(scaled, dtype=torch.float32, device=device)
    target = torch.as_tensor(labels.astype(np.float32), device=device)
    train = np.flatnonzero(train_mask)

    predictions = []
    for seed in (261, 433):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = nn.Sequential(
            nn.Dropout(.10), nn.Linear(inputs.shape[1], 192),
            nn.LayerNorm(192), nn.GELU(), nn.Dropout(.30),
            nn.Linear(192, 64), nn.GELU(), nn.Dropout(.20), nn.Linear(64, 1)
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0012, weight_decay=.025)
        criterion = nn.BCEWithLogitsLoss()
        snapshots = []
        for epoch in range(12):
            model.train()
            for batch in np.array_split(rng.permutation(train), (len(train) + 255) // 256):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs[batch]).squeeze(1), target[batch])
                loss.backward()
                optimizer.step()
            if epoch in (5, 8, 11):
                model.eval()
                with torch.inference_mode():
                    scores = torch.cat([model(x).squeeze(1).sigmoid() for x in inputs.split(1024)])
                    snapshots.append(scores.cpu().numpy())
        predictions.append(np.mean(snapshots, axis=0))
    return np.mean(predictions, axis=0)


# %% 5. Обучение и проверка
def fit(data, vectors, train, threads, device):
    with threadpool_limits(limits=1):
        X = text_features(data, train)
    frame = pd.DataFrame(X)
    for column, values in enumerate(data.categories.T, start=X.shape[1]):
        frame[column] = values
    model = CatBoostClassifier(
        iterations=1000, depth=6, learning_rate=.060, l2_leaf_reg=7,
        thread_count=threads, random_seed=239, allow_writing_files=False,
        one_hot_max_size=12, max_ctr_complexity=1, verbose=False,
    )
    model.fit(frame[train], data.matches_target[train],
              cat_features=list(range(X.shape[1], frame.shape[1])))
    classic = model.predict_proba(frame, thread_count=threads)[:, 1]
    neural = fit_neural(vectors, X, data.matches_target, train, device)
    return (classic + neural) / 2

def best_price(data, scores):
    rows = pd.DataFrame({"chat": data.chat_index, "score": scores, "price": [s[-1] for s in data.spans]})
    top = rows.sort_values("score", kind="stable").drop_duplicates("chat", keep="last")
    chats = pd.DataFrame(data.chats, columns=["split", "chat_id", "vertical", "target"])
    return chats.join(top.set_index("chat")).fillna({"score": -np.inf, "price": "NONE"})

def validation_thresholds(dialogs):
    grid = np.round(np.arange(.08, .751, .01), 2)
    thresholds, results = {}, []
    for vertical in VERTICALS:
        group = dialogs.loc[dialogs.vertical == vertical]
        accept = group.score.to_numpy()[None, :] >= grid[:, None]
        exact = ((group.price == group.target) & (group.target != "NONE")).to_numpy()
        total = (group.target != "NONE").sum()
        scores = 2 * (accept & exact).sum(axis=1) / np.maximum(1, total + accept.sum(axis=1))
        smoothed = np.array([scores[max(0, i - 3):i + 4].mean() for i in range(len(grid))])
        stable = .60 * scores + .40 * smoothed
        best = max(range(len(grid)), key=lambda i: (stable[i], scores[i], -abs(grid[i] - .35)))
        thresholds[vertical] = grid[best]
        results.append(scores[best])
        print(f"{vertical}: {scores[best]:.5f}")
    print(f"Макро-F1: {np.mean(results):.5f}")
    return thresholds


# %% 6. Запуск и сохранение ответа
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--encoder", default="cointegrated/rubert-tiny2")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    data = load_data(args.data_dir)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vectors = encode_candidates(data, args.encoder, device)
    splits = np.array([chat[0] for chat in data.chats])[data.chat_index]
    train, val = splits == "train", splits == "val"

    print("Проверка на val.csv", flush=True)
    scores = fit(data, vectors, train, args.threads, device)
    thresholds = validation_thresholds(best_price(data, scores).query("split == 'val'"))

    print("Готовим предсказания для test.csv", flush=True)
    scores = fit(data, vectors, train | val, args.threads, device)
    test = best_price(data, scores).query("split == 'test'").copy()
    test["target_price"] = test.price.where(test.score >= test.vertical.map(thresholds), "NONE")
    if test.chat_id.duplicated().any():
        raise ValueError("В test.csv есть повторяющиеся chat_id")
    output = args.data_dir / "answer.csv"
    test[["chat_id", "target_price"]].to_csv(output, index=False, encoding="utf-8")
    print(f"{output}: {len(test)} строк")

if __name__ == "__main__":
    main()
