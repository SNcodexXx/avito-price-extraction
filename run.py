import argparse
import csv
import json
import math
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import normalize as normalize_embeddings
from threadpoolctl import threadpool_limits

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
WORD_AMOUNT = re.compile(rf"(?<![\w]){NUMBER_WORDS}(?![\w])", re.IGNORECASE)
CURRENCY = (
    r"(?:руб(?:л(?:ей|я|ль|ём|е)?)?|р[эp]?|₽|€|\$|у\.? ?е\.?|доллар(?:ов|а)?|дирхам)"
)
SCALE = r"(?:т(?:ы(?:сяч[аиуе]?|сч?|щ[аи]?|ч|м)?|ич|сч|иш|ч|р|ок|ыр)?|тис(?:ич)?|тисяч|тысяч|м(?:лн?|ил(?:лион(?:а|ов)?|ион(?:а|ов)?)?|л\.н|иль)?|лям(?:а|ов)?|лимона?|[кk]{1,2}|сот|штук|лур|ҳазор)"
PRICE_UNIT = re.compile(
    rf"{HORIZONTAL_SPACE}*\.?{HORIZONTAL_SPACE}*(?:{SCALE}(?![а-яa-zё])(?:\.?{HORIZONTAL_SPACE}*{CURRENCY}(?![а-яa-zё]))?|{CURRENCY}(?![а-яa-zё])|[oо]{{3}}{HORIZONTAL_SPACE}+рублей)",
    re.IGNORECASE,
)
SECOND_AMOUNT = re.compile(
    rf"{HORIZONTAL_SPACE}+{NUMBER_PATTERN}(?:{PRICE_UNIT.pattern})?", re.IGNORECASE
)
PAYMENT_SUFFIX = re.compile(
    rf"(?:{HORIZONTAL_SPACE}*(?:/мес(?:яц)?|/час|/м2|/кг|[+]\s*(?:сч[её]тчики|коммуналка|ку))|{HORIZONTAL_SPACE}+(?:в (?:месяц|сутки)|за (?:квадрат|куб|человека)|с (?:ку|ндс)|нал|максимум|потолок|ежемесячный))(?![а-яa-zё])",
    re.IGNORECASE,
)
RANGE_SEPARATOR = re.compile(
    rf"{HORIZONTAL_SPACE}*(?:[-−–—/]|до|или){HORIZONTAL_SPACE}*(?=\d)", re.IGNORECASE
)
NON_PRICE_TEXT = re.compile(r"<[^<>\n]{1,95}>|\\u[0-9A-Fa-f]{4}|https?://\S+")
DIGIT_RUN = re.compile(r"\d+")


def normalize(s):
    return re.sub(
        r"\s+",
        " ",
        re.sub(r"\d+(?:[.,]\d+)*", " # ", NON_PRICE_TEXT.sub(" @ ", s.lower())),
    ).strip()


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
        if is_word and re.match(r"мил|лям|лимон|миль|полмил", fragment):
            return 1e6, 2, 0
        if is_word and re.match(r"тыс|тыщ|сотк|десятк|полтин", fragment):
            return 1e3, 1, 0
        return 0, 0, 0

    digits = re.sub(r"\s+", "", match[0])
    parts = re.split(r"[.,]", digits)
    if len(parts) > 1:
        separator = "" if len(parts) > 2 or len(parts[-1]) == 3 else "."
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
    return math.log10(abs(amount) + 1)


WORD_TOKEN = re.compile(r"[а-яa-zё]{2,}", re.IGNORECASE)
GREETING_WORDS = re.compile(
    r"\b(?:здр\w*|добрый|доброе|добрая|доброй|доброго|вечер|утро|вечера|день|привет(?:ствую)?|добрыйдень|пожалуйста)\b",
    re.IGNORECASE,
)


PATTERNS = [
    r"\b(?:забер|забир|забра|куп|приобре|возьм|оформ|сним|снят|съем|аренд)\w*",
    r"\b(?:отда|прода|уступ|сдад|сда[её]|отпуст)\w*",
    r"\b(?:предло|предла|предлог)\w*",
    r"\b(?:бюджет|располага|рассчитыва|потолок|максим|лимит|предел|пределах|гранич)\w*",
    r"\b(?:готов|соглас|устро|подойд|подош|рассмотр|рассмат|устраива|интерес|вариант)\w*",
    r"\b(?:торг|договор|по рукам|сойтись|сойдем|сойд[её]м)\w*",
    r"\b(?:есть|имеется|на руках|в наличии|набер|наскреб|собер)\w*",
    r"\b(?:цена|цене|цену|сумма|стоим|сколько|поч[её]м)\w*",
    r"\b(?:ски|сниз|дешев|дорог|прибав|сбав|выч|сдела|доплат|накин)\w*",
    r"\b(?:достав|пересыл|транспор|курьер|комисс|почта|самовывоз)\w*",
    r"\b(?:обмен|бартер|взамен|меняю|доплат|рассроч|ипотек|залог|предопл|кредит|налог)\w*",
    r"\b(?:день|дня|дней|час|минут|номер|год|лет|мес|площ|кв|размер|цвет|вес|адрес|улиц|маршрут)\w*",
    r"\b(?:руб|тыс|тыщ|млн|миллион|денег|деньги|наличн)\w*|₽",
    r"\b(?:выше|ниже|больше|меньше|дороже|дешевле|только|всего)\b",
    r"\b(?:нет|увы|неа|отказ|без торга|не прода|не отд|не годит|откаж|спасибо|дорого|мало|дёшев)\w*",
    r"\b(?:да|хорошо|договорились|согласен|ок|давайте|устраивает)\b",
    r"\b(?:рын|озон|авито|другой|другие|новый|магазин|нашел|наш[её]л|видел|стоит|прода[её]тся|нашла|нашли|продал|купил|взял)\w*",
    r"\b(?:по|за|до|от|на|из|около|под|выше|ниже)\s*$",
    r"^[\s,.]*(?:это|этою|было|будет|стоит|торг|скидка|за|до|р\b|тыс\b)",
]
PATTERNS = [re.compile(pattern, re.IGNORECASE) for pattern in PATTERNS]
VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def conversation_features(messages, vertical):
    texts = [m["text"] or "" for m in messages]
    normalized = [normalize(text) for text in texts]
    spans = [extract_spans(text) for text in texts]
    amounts = [
        [price_value(text[start:end]) for start, end, _, _ in turns]
        for text, turns in zip(texts, spans)
    ]
    buyers = [i for i, message in enumerate(messages) if not message["side"]]
    sellers = [i for i, message in enumerate(messages) if message["side"]]
    buyer_order = {message: i for i, message in enumerate(buyers)}
    candidates = [
        (i, start, end, anchor, kind, value)
        for i in buyers
        for (start, end, anchor, kind), value in zip(spans[i], amounts[i])
    ]
    groups = defaultdict(list)
    for i, start, end, anchor, _, value in candidates:
        groups[i, anchor].append((start, end, value))
    anchor_order = {anchor: i for i, anchor in enumerate(sorted(groups))}
    repeats = Counter(texts[i][start:end].lower() for i, start, end, *_ in candidates)
    numbers = {(i, anchor, value[2]) for i, _, _, anchor, _, value in candidates}
    number_repeats = Counter(value for _, _, value in numbers)
    anchors_per_turn = [len({anchor for _, _, anchor, _ in turn}) for turn in spans]
    buyer_context = " | ".join(normalized[i][:400] for i in buyers if spans[i])[:1600]

    for i, start, end, anchor, kind, (amount, unit, value) in candidates:
        raw = texts[i]
        fragment = raw[start:end]
        left_raw, right_raw = raw[:start], raw[end:]
        left, right = normalize(left_raw), normalize(right_raw)
        left_clause = re.split(r"[!?\n;]|\.(?!\d)", left_raw)[-1][-160:]
        right_clause = re.split(r"[!?\n;]|(?<!\d)\.", right_raw)[0][:160]
        clause = f"{normalize(left_clause)} __price__ {normalize(right_clause)}"
        digit_shape = re.sub(r"\d", "9", fragment.lower())
        short_shape = re.sub(r"\d+", "9", fragment.lower())
        match = re.search(NUMBER_PATTERN, fragment)
        suffix = fragment[match.end():].lower().strip() if match else ""
        head = re.search(r"[а-яa-zё]+", fragment, re.IGNORECASE)

        buyer_pos = buyer_order[i]
        seller_pos = bisect_left(sellers, i)
        prev_buyer = buyers[buyer_pos - 1] if buyer_pos else -1
        next_buyer = buyers[buyer_pos + 1] if buyer_pos + 1 < len(buyers) else -1
        prev_seller = sellers[seller_pos - 1] if seller_pos else -1
        next_seller = sellers[seller_pos] if seller_pos < len(sellers) else -1
        nearby = (prev_seller, next_seller, prev_buyer, next_buyer)
        prev_s, next_s, prev_b, next_b = [
            normalized[index][:limit] if index >= 0 else ""
            for index, limit in zip(nearby, (240, 240, 220, 220))
        ]
        prior_s = ""
        if seller_pos >= 2 and i - sellers[seller_pos - 2] < 6:
            prior_s = normalized[sellers[seller_pos - 2]][:150]
        following_s = ""
        if seller_pos + 1 < len(sellers) and sellers[seller_pos + 1] - i < 6:
            following_s = normalized[sellers[seller_pos + 1]][:180]

        key = (i, anchor)
        variants = groups[key]
        same_start = [(stop, number) for first, stop, number in variants if first == start]
        other_groups = [group for other, group in groups.items() if other != key]
        other_amounts = [number for group in other_groups for _, _, number in group]
        after_range = bool(re.search(r"(?:-|−|–|—|/|\bдо|\bили)\s*$", left_raw)) and bool(
            re.search(r"\d+[\s–—−\-/]*\s*$", left_raw)
            or re.search(r"\d\s*(?:к|т|тыс\.?|млн)?\s+до\s*$", left_raw, re.IGNORECASE)
        )
        before_range = bool(
            RANGE_SEPARATOR.match(right_raw) or RANGE_SEPARATOR.match(raw[variants[-1][1]:])
        )
        n_messages, length = len(texts), len(raw)
        log_price, log_value = log_amount(amount), log_amount(value)
        numeric = [
            VERTICALS.index(vertical), n_messages, len(buyers), len(sellers),
            length, len(left), len(right), i, i / max(1, n_messages - 1),
            buyer_pos, len(buyers) - buyer_pos - 1, start, end, len(fragment),
            start / max(length, 1), end / max(length, 1),
            *(fragment.count(mark) for mark in " .,"),
            len(suffix), sum(c.isdigit() for c in fragment),
            fragment[-1] == ".", fragment[-1].isdigit(), fragment[-1].isalpha(),
            fragment[-1] in "₽€$", fragment[0].isdigit(), fragment.isupper(),
            unit, kind, log_price, log_value,
            *(value % step == 0 for step in (100, 10, 5, 1)),
            amount % 1000 == 0, after_range, before_range,
            bool(left_raw and left_raw[-1].isalnum()),
            bool(right_raw and right_raw[0].isalnum()),
            *(bool(re.match(pattern, right_raw)) for pattern in (r"\s*[?]", r"\s*[.,!;]", r"\s*$")),
            bool(re.match(r"^\s*$", left_raw)),
            len(WORD_TOKEN.findall(left)), len(WORD_TOKEN.findall(right)),
            len(WORD_TOKEN.findall(GREETING_WORDS.sub("", left + " " + right))),
            sum(c.isdigit() for c in left_raw[-100:]), sum(c.isdigit() for c in right_raw[:100]),
            len(candidates), len(groups), anchor_order[key], len(groups) - anchor_order[key] - 1,
            len(spans[i]), anchors_per_turn[i], len(variants), repeats[fragment.lower()],
            number_repeats[value], end == max(stop for _, stop, _ in variants),
            start == min(first for first, _, _ in variants),
            sum(stop > end for stop, _ in same_start),
            log_amount(max(number[0] for _, number in same_start)) - log_price,
            log_amount(max((number[0] for number in other_amounts), default=0)) - log_price,
            log_amount(max((number[2] for number in other_amounts), default=0)) - log_value,
            sum(any(number[0] > max(0, amount) for _, _, number in group) for group in other_groups),
            prev_seller >= 0, next_seller >= 0,
            i - prev_seller if prev_seller >= 0 else -1,
            next_seller - i if next_seller >= 0 else -1,
            len(prev_s), len(next_s), len(prev_b), len(next_b),
            prev_seller == i - 1, next_seller == i + 1,
            "<VOICE>" in raw, "подробности" in raw.lower(),
            len(WORD_TOKEN.findall(prev_s)), len(WORD_TOKEN.findall(next_s))
        ]
        for index in nearby:
            turn_amounts = amounts[index] if index >= 0 else []
            gaps = [log_amount(number[0]) - log_price for number in turn_amounts]
            numeric.extend([
                len(turn_amounts), min(map(abs, gaps), default=-1),
                min(gaps, default=-99), max(gaps, default=-99),
                amount > 0 and any(number[0] == amount for number in turn_amounts),
                value > 0 and any(number[2] == value for number in turn_amounts),
                log_amount(max((number[2] for number in turn_amounts), default=0)) - log_value,
            ])
        for context in (left[-125:], right[:125], prev_s, next_s, prev_b, next_b):
            numeric.extend(bool(pattern.search(context)) for pattern in PATTERNS)

        left_words = WORD_TOKEN.findall(left[-50:])
        right_words = WORD_TOKEN.findall(right[:50])
        categories = [
            vertical, digit_shape, short_shape, suffix, head[0].lower() if head else "",
            left_words[-1] if left_words else "", right_words[0] if right_words else "",
            left[-1:] or "_", right[:1] or "_",
            "#" if fragment[-1].isdigit() else fragment[-1],
            str(int(value))[-2:] if value < 1e15 else "_",
        ]
        contexts = [
            f"{left[-180:]} __price__ {right[:180]}",
            f"{left[-100:]} __shape_{normalize(fragment)} {right[:115]}",
            f" {prev_s} __buyer__ {left[-100:]} __price__ {right[:150]} __seller__ {next_s} ",
            f" {prev_s} {prior_s} __next__ {next_s} {following_s} __buyeradj__ {prev_b} __next__ {next_b} ",
            buyer_context,
            f"{left[-26:]} | {digit_shape} | {right[:27]}",
            f"{vertical.lower()} {clause}",
            f"{digit_shape} | {left[-12:]} | {normalize(right_raw[:24])}",
        ]
        yield (i, anchor, start, end, fragment), numeric, categories, contexts


@dataclass
class CandidateData:
    numeric: np.ndarray
    categories: np.ndarray
    contexts: list
    chat_index: np.ndarray
    chats: list
    matches_target: np.ndarray
    spans: list

    def rows_for(self, *splits):
        include_chat = np.array([chat[0] in splits for chat in self.chats])
        return include_chat[self.chat_index]


def load_candidates(paths):
    numeric, categories, contexts = [], [], []
    chat_index, chats, matches_target, spans = [], [], [], []
    for split in ("train", "val", "test"):
        with paths[split].open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                index = len(chats)
                vertical = row["vertical"]
                target = row.get("target")
                chats.append((split, row["chat_id"], vertical, target))
                messages = json.loads(row["payload"])
                for span, features, category, text in conversation_features(
                    messages, vertical
                ):
                    numeric.append(features)
                    categories.append(category)
                    contexts.append(text)
                    chat_index.append(index)
                    matches_target.append(span[-1] == target)
                    spans.append(span)
    return CandidateData(
        numeric=np.asarray(numeric, dtype=np.float32),
        categories=np.asarray(categories),
        contexts=list(zip(*contexts)),
        chat_index=np.asarray(chat_index),
        chats=chats,
        matches_target=np.asarray(matches_target, dtype=np.int8),
        spans=spans,
    )


CHAR_NGRAMS = {"analyzer": "char", "ngram_range": (2, 5)}
LONG_CHAR_NGRAMS = {"analyzer": "char", "ngram_range": (1, 6)}
WORD_NGRAMS = {"token_pattern": r"(?u)[\w#@]+|[^\s\w]", "ngram_range": (1, 3)}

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


MODEL_NAME = "cointegrated/rubert-tiny2"


def encode_candidates(data, model_name, threads):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = AutoModel.from_pretrained(model_name, add_pooling_layer=False).to(device).eval()
    vertical_words = dict(zip(VERTICALS, ["товар", "транспорт", "недвижимость", "услуги"]))
    vertical_tokens = {
        name: tokenizer.encode(word, add_special_tokens=False)
        for name, word in vertical_words.items()
    }
    texts = []
    for local, replies, span in zip(data.contexts[0], data.contexts[2], data.spans):
        before, _, after = local.partition("__price__")
        seller, _, rest = replies.partition("__buyer__")
        _, _, next_seller = rest.rpartition("__seller__")
        shape = "".join("#" if char.isdigit() else char for char in span[-1].lower())
        texts.append((before[-100:], after[:100], seller[:66], next_seller[:66], shape))

    tokens = [
        tokenizer(list(column), add_special_tokens=False, verbose=False).input_ids
        for column in zip(*texts)
    ]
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


def fit_neural(vectors, features, labels, train_mask, threads):
    import torch
    from torch import nn

    torch.set_num_threads(threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    matrix = np.column_stack((vectors, features))
    scaler = StandardScaler().fit(matrix[train_mask])
    scaled = scaler.transform(matrix).clip(-8, 8).astype(np.float32)
    inputs = torch.as_tensor(scaled, device=device)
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
            batches = np.array_split(rng.permutation(train), int(np.ceil(len(train) / 256)))
            for batch in batches:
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


def quality_scores(data, base_scores, vectors, training_rows, prediction_rows):
    scores = base_scores.copy()
    verticals = data.categories[:, 0]
    suffix, notation = data.categories[:, 3], data.categories[:, 2]
    with threadpool_limits(limits=1):
        pca = PCA(n_components=128, svd_solver="randomized", random_state=427)
        embeddings = normalize_embeddings(pca.fit(vectors[training_rows]).transform(vectors))
        for vertical in ("Goods", "Services"):
            reference = np.flatnonzero(training_rows & (verticals == vertical))
            queries = np.flatnonzero(prediction_rows & (verticals == vertical))
            if not len(reference):
                continue
            reference_vectors = embeddings[reference]
            chats = data.chat_index[reference]
            labels = data.matches_target[reference]
            shortlist = min(64, len(reference))

            for start in range(0, len(queries), 128):
                rows = queries[start:start + 128]
                similarity = embeddings[rows] @ reference_vectors.T
                similarity += 0.045 * (suffix[rows, None] == suffix[None, reference])
                similarity += 0.025 * (notation[rows, None] == notation[None, reference])
                neighbors = np.argpartition(similarity, -shortlist, axis=1)[:, -shortlist:]
                scores_from_neighbors = np.empty(len(rows), dtype=np.float32)
                for j, (distances, nearby) in enumerate(zip(similarity, neighbors, strict=True)):
                    ranked = nearby[np.argsort(-distances[nearby], kind="stable")]
                    first_in_chat = np.unique(chats[ranked], return_index=True)[1]
                    examples = ranked[np.sort(first_in_chat)[:22]]
                    weights = np.exp(18 * (distances[examples] - distances[examples[0]]))
                    scores_from_neighbors[j] = np.average(labels[examples], weights=weights)
                scores[rows] = 0.90 * base_scores[rows] + 0.10 * scores_from_neighbors

    realty = np.flatnonzero(prediction_rows & (verticals == "Realty"))
    price_groups = {}
    groups = []
    for row in realty:
        key = (data.chat_index[row], data.spans[row][-1])
        groups.append(price_groups.setdefault(key, len(price_groups)))
    realty_scores = base_scores[realty]
    repeated = np.bincount(groups, weights=realty_scores)[groups] - realty_scores
    scores[realty] += 0.12 * (1 - realty_scores) * np.clip(repeated, 0, 0.75)
    return scores


NONE = "NONE"
THRESHOLDS = np.round(np.arange(0.08, 0.751, 0.01), 2)


def dialogue_predictions(data, scores, split):
    candidates = pd.DataFrame(
        {
            "chat": data.chat_index,
            "fragment": [span[-1] for span in data.spans],
            "score": scores,
        }
    )
    best = candidates.sort_values("score", kind="stable").drop_duplicates(
        "chat", keep="last"
    )
    dialogs = pd.DataFrame(
        data.chats, columns=["split", "chat_id", "vertical", "target"]
    )
    dialogs = dialogs.join(best.set_index("chat"))
    dialogs["fragment"] = dialogs["fragment"].fillna(NONE)
    dialogs["score"] = dialogs["score"].fillna(-np.inf)
    return dialogs.loc[dialogs["split"] == split]


def apply_thresholds(dialogs, thresholds):
    cutoff = dialogs["vertical"].map(thresholds)
    return dialogs["fragment"].where(dialogs["score"] >= cutoff, NONE)


def tune_thresholds(dialogs):
    thresholds, results = {}, []
    for vertical in VERTICALS:
        group = dialogs.loc[dialogs["vertical"] == vertical]
        accept = group["score"].to_numpy()[None, :] >= THRESHOLDS[:, None]
        has_price = group["target"] != NONE
        exact = ((group["fragment"] == group["target"]) & has_price).to_numpy()
        true = has_price.sum()
        predicted = accept.sum(axis=1)
        correct = (accept & exact).sum(axis=1)
        f1 = 2 * correct / np.maximum(1, true + predicted)
        smoothed = np.array([f1[max(0, i - 3):i + 4].mean() for i in range(len(f1))])
        stable = 0.60 * f1 + 0.40 * smoothed
        best = max(
            range(len(THRESHOLDS)),
            key=lambda i: (stable[i], f1[i], -abs(THRESHOLDS[i] - 0.35)),
        )
        thresholds[vertical] = float(THRESHOLDS[best])
        results.append((vertical, f1[best], correct[best], predicted[best], true, THRESHOLDS[best]))
    return thresholds, pd.DataFrame(results, columns=["vertical", "F1", "C", "P", "T", "threshold"])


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


def predict_scores(data, training_rows, validation_rows, vectors, threads):
    text, amount_index = text_scores(data, training_rows)
    features = add_text_features(data.numeric, text, data.chat_index, amount_index)
    classic = fit_classic(data, features, training_rows, validation_rows, threads)
    neural = fit_neural(vectors, features, data.matches_target, training_rows, threads)
    scores = (classic + neural) / 2
    prediction_rows = validation_rows if validation_rows is not None else data.rows_for("test")
    return quality_scores(data, scores, vectors, training_rows, prediction_rows)


def main():
    parser = argparse.ArgumentParser(description="Собрать answer.csv для задания Авито.")
    parser.add_argument("data_dir", type=Path, help="Папка с train.csv, val.csv и test.csv")
    parser.add_argument("--encoder", default=MODEL_NAME)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    paths = {split: args.data_dir / f"{split}.csv" for split in ("train", "val", "test")}
    data = load_candidates(paths)
    print(f"Кандидатов: {len(data.spans):,}. Считаем эмбеддинги RuBERT.", flush=True)
    vectors = encode_candidates(data, args.encoder, args.threads)

    print("Обучаем модели на train.csv.", flush=True)

    validation = predict_scores(data, data.rows_for("train"), data.rows_for("val"), vectors, args.threads)
    thresholds, report = tune_thresholds(dialogue_predictions(data, validation, "val"))
    print(report.to_string(index=False))
    print(f"Макро-F1 на val.csv: {report['F1'].mean():.5f}")

    print("Обучаем модели на train.csv и val.csv для предсказаний на тесте.", flush=True)
    test_scores = predict_scores(data, data.rows_for("train", "val"), None, vectors, args.threads)
    test = dialogue_predictions(data, test_scores, "test")
    write_submission(test, thresholds, paths["test"], args.data_dir / "answer.csv")


if __name__ == "__main__":
    main()
