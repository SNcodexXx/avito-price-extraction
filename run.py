import argparse
import csv
import json
import math
import re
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

    def add_span(start, stop, anchor, kind):
        if (
            stop > start
            and raw[start:stop].strip() == raw[start:stop]
            and stop - start < 72
        ):
            spans.setdefault((start, stop), (anchor, kind))

    def add_price_variants(start, stop, anchor, kind):
        add_span(start, stop, anchor, kind)
        if raw[stop : stop + 1] == ".":
            add_span(start, stop + 1, anchor, kind)
        unit_match = PRICE_UNIT.match(text, stop)
        ends = [stop]
        if unit_match:
            for match in re.finditer(
                r"[A-Za-zА-Яа-яЁё]+|[₽€$]", text[stop : unit_match.end()]
            ):
                end = stop + match.end()
                if end < unit_match.end() and end > 0 and text[end : end + 1].isalpha():
                    continue
                add_span(start, end, anchor, kind)
                ends.append(end)
                if text[end : end + 1] == ".":
                    add_span(start, end + 1, anchor, kind)
            end = unit_match.end()
            if text[stop:end].strip(" .").lower() in (
                "млн",
                "м",
                "мил",
                "тыс",
                "тысяч",
                "мл",
                "лям",
                "л",
                "миллион",
            ):
                more = SECOND_AMOUNT.match(text, end)
                if more:
                    add_span(start, more.end(), anchor, kind + 2)
        for end in (ends[0], ends[-1]):
            tail = PAYMENT_SUFFIX.match(text, end)
            if tail:
                add_span(start, tail.end(), anchor, kind + 2)
        return ends[-1]

    for match in DIGIT_AMOUNT.finditer(text):
        start, stop = match.span()
        chunks = list(DIGIT_RUN.finditer(match[0]))
        starts = [start]
        starts.extend(
            start + part.start()
            for part in chunks[1:]
            if match[0][part.start() - 1] in " \t\u00a0\u202f"
        )
        for variant_start in starts:
            end = add_price_variants(variant_start, stop, start, 0)
            for part in chunks[:-1]:
                boundary = start + part.end()
                if boundary > variant_start and (
                    text[boundary].isspace()
                    or (text[boundary] in ".,:" and len(chunks) > 2)
                ):
                    add_price_variants(variant_start, boundary, start, 1)
        if len(chunks) == 1 or len(chunks) == 2:
            end = add_price_variants(start, stop, start, 0)
        separator = RANGE_SEPARATOR.match(text, end)
        if separator:
            upper_bound = DIGIT_AMOUNT.match(text, separator.end())
            if upper_bound:
                range_end = upper_bound.end()
                add_span(start, range_end, start, 3)
                unit_match = PRICE_UNIT.match(text, range_end)
                if unit_match:
                    add_span(start, unit_match.end(), start, 3)
    for match in WORD_AMOUNT.finditer(text):
        start, stop = match.span()
        for word_index in range(5):
            end = add_price_variants(start, stop, start, 5)
            if end > stop and (
                "миллион" in text[start:stop].lower()
                or "тысяч" in text[start:end].lower()
            ):
                stop = end
            gap = re.match(rf"{HORIZONTAL_SPACE}+", text[stop:])
            if not gap:
                break
            next_word = WORD_AMOUNT.match(text, stop + gap.end())
            if not next_word:
                if word_index == 0 and re.match(
                    r"мил|лям|тыс|лимон", text[start:stop], re.IGNORECASE
                ):
                    next_number = re.match(
                        rf"(?:за{HORIZONTAL_SPACE}+)?{NUMBER_PATTERN}",
                        text[stop + gap.end() :],
                    )
                    if next_number:
                        add_price_variants(
                            start, stop + gap.end() + next_number.end(), start, 7
                        )
                break
            stop = next_word.end()
    return sorted(
        (start, stop, anchor, k) for (start, stop), (anchor, k) in spans.items()
    )


def price_value(fragment):
    fragment = fragment.lower()
    number_match = re.search(NUMBER_PATTERN, fragment)
    word_match = WORD_AMOUNT.match(fragment)
    unit_kind = 0
    if not number_match:
        if word_match:
            unit_kind = (
                2
                if re.match(r"мил|лям|лимон|миль|полмил", fragment)
                else 1
                if re.match(r"тыс|тыщ|сотк|десятк|полтин", fragment)
                else 0
            )
            return (
                (1e6 if unit_kind == 2 else 1e3 if unit_kind == 1 else 0),
                unit_kind,
                0,
            )
        return 0, 0, 0
    number = number_match[0]
    digits = re.sub(r"\s+", "", number)
    if re.search(r"[.,]", digits):
        number_parts = re.split(r"[.,]", digits)
        if len(number_parts) > 2 or len(number_parts[-1]) == 3:
            digits = "".join(number_parts)
        else:
            digits = ".".join(number_parts)
    try:
        number_value = float(digits)
    except ValueError:
        number_value = float(DIGIT_RUN.search(digits)[0])
    unit = fragment[number_match.end() :].strip(" .")
    if re.match(r"(?:м(?:л|ил|[. ])|лям|лимон|м\b|кк)", unit) or (
        word_match and re.match(r"мил|лям|лимон", fragment)
    ):
        unit_kind = 2
    elif re.match(r"(?:т|к\b|k\b)", unit):
        unit_kind = 1
    elif re.match(r"(?:р|₽|\$|€)", unit):
        unit_kind = 3
    amount = min(number_value, 1e15) * (
        1000 if unit_kind == 1 else 1e6 if unit_kind == 2 else 1
    )
    return amount, unit_kind, number_value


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
    messages_text = [m["text"] or "" for m in messages]
    sides = [bool(m["side"]) for m in messages]
    normalized = [normalize(s) for s in messages_text]
    message_spans = [extract_spans(s) for s in messages_text]
    message_amounts = [
        [price_value(raw[start:end]) for start, end, anchor, kind in spans]
        for raw, spans in zip(messages_text, message_spans)
    ]
    buyer_candidates = [
        (message_idx, start, end, anchor, kind, candidate_value)
        for message_idx, (spans, amounts) in enumerate(
            zip(message_spans, message_amounts)
        )
        if not sides[message_idx]
        for (start, end, anchor, kind), candidate_value in zip(spans, amounts)
    ]
    buyers = [message_idx for message_idx, s in enumerate(sides) if not s]
    sellers = [message_idx for message_idx, s in enumerate(sides) if s]
    buyer_groups = sorted(
        {(message_idx, anchor) for message_idx, _, _, anchor, _, _ in buyer_candidates}
    )
    anchor_order = {key: position for position, key in enumerate(buyer_groups)}
    anchor_counts = Counter(
        (message_idx, anchor)
        for message_idx, start, end, anchor, kind, candidate_value in buyer_candidates
    )
    fragment_counts = Counter(
        messages_text[message_idx][start:end].lower()
        for message_idx, start, end, anchor, kind, candidate_value in buyer_candidates
    )
    number_anchors = {
        (candidate_value[2], message_idx, anchor)
        for message_idx, _, _, anchor, _, candidate_value in buyer_candidates
    }
    number_repetitions = Counter(number for number, _, _ in number_anchors)
    variants_by_anchor = defaultdict(list)
    for message_idx, start, end, anchor, kind, candidate_value in buyer_candidates:
        variants_by_anchor[message_idx, anchor].append(
            (start, end, kind, candidate_value)
        )
    combined = " | ".join(
        normalized[message_idx][:400]
        for message_idx in buyers
        if message_spans[message_idx]
    )[:1600]
    for message_idx, start, end, anchor, kind, (
        amount,
        unit_kind,
        number_value,
    ) in buyer_candidates:
        raw = messages_text[message_idx]
        fragment = raw[start:end]
        left_raw, right_raw = raw[:start], raw[end:]
        left, right = normalize(left_raw), normalize(right_raw)
        left_window, right_window = left_raw[-100:], right_raw[:100]
        left_clause = re.split(r"[!?\n;]|\.(?!\d)", left_raw)[-1][-160:]
        right_clause = re.split(r"[!?\n;]|(?<!\d)\.", right_raw)[0][:160]
        local_clause = normalize(left_clause) + " __price__ " + normalize(right_clause)
        digit_shape = re.sub(r"\d", "9", fragment.lower())
        short_digit_shape = re.sub(r"\d+", "9", fragment.lower())
        number_match = re.search(NUMBER_PATTERN, fragment)
        suffix = fragment[number_match.end() :].lower().strip() if number_match else ""
        head = re.search(r"[а-яa-zё]+", fragment, re.IGNORECASE)
        earlier_sellers = [z for z in reversed(sellers) if z < message_idx]
        later_sellers = [z for z in sellers if z > message_idx]
        earlier_buyers = [z for z in reversed(buyers) if z < message_idx]
        later_buyers = [z for z in buyers if z > message_idx]
        prev_seller_idx = earlier_sellers[0] if earlier_sellers else -1
        next_seller_idx = later_sellers[0] if later_sellers else -1
        prev_buyer_idx = earlier_buyers[0] if earlier_buyers else -1
        next_buyer_idx = later_buyers[0] if later_buyers else -1
        prev_seller = normalized[prev_seller_idx][:240] if earlier_sellers else ""
        next_seller = normalized[next_seller_idx][:240] if later_sellers else ""
        prev_buyer = normalized[prev_buyer_idx][:220] if earlier_buyers else ""
        next_buyer = normalized[next_buyer_idx][:220] if later_buyers else ""
        following_seller = (
            normalized[later_sellers[1]][:180]
            if len(later_sellers) > 1 and later_sellers[1] - message_idx < 6
            else ""
        )
        prior_seller = (
            normalized[earlier_sellers[1]][:150]
            if len(earlier_sellers) > 1 and message_idx - earlier_sellers[1] < 6
            else ""
        )
        after_ranges = bool(
            re.search(r"(?:-|−|–|—|/|\bдо|\bили)\s*$", left_raw)
        ) and bool(
            re.search(r"\d+[\s–—−\-/]*\s*$", left_raw)
            or re.search(r"\d\s*(?:к|т|тыс\.?|млн)?\s+до\s*$", left_raw, re.IGNORECASE)
        )
        before_ranges = bool(RANGE_SEPARATOR.match(right_raw)) or bool(
            RANGE_SEPARATOR.match(raw[variants_by_anchor[message_idx, anchor][-1][1] :])
        )
        variants = variants_by_anchor[message_idx, anchor]
        same_start_values = [
            candidate_value
            for variant_start, variant_end, variant_kind, candidate_value in variants
            if variant_start == start
        ]
        other_values = [
            candidate_value
            for z, variant_start, variant_end, variant_anchor, variant_kind, candidate_value in buyer_candidates
            if (z, variant_anchor) != (message_idx, anchor)
        ]
        numeric = [
            VERTICALS.index(vertical),
            len(messages_text),
            len(buyers),
            len(sellers),
            len(raw),
            len(left),
            len(right),
            message_idx,
            message_idx / max(1, len(messages_text) - 1),
            buyers.index(message_idx),
            len(buyers) - buyers.index(message_idx) - 1,
            start,
            end,
            len(fragment),
            start / max(len(raw), 1),
            end / max(len(raw), 1),
            fragment.count(" "),
            fragment.count("."),
            fragment.count(","),
            len(suffix),
            sum(c.isdigit() for c in fragment),
            fragment[-1] == ".",
            fragment[-1].isdigit(),
            fragment[-1].isalpha(),
            fragment[-1] in "₽€$",
            fragment[0].isdigit(),
            fragment.isupper(),
            unit_kind,
            kind,
            log_amount(amount),
            log_amount(number_value),
            number_value % 100 == 0,
            number_value % 10 == 0,
            number_value % 5 == 0,
            number_value % 1 == 0,
            amount % 1000 == 0,
            after_ranges,
            before_ranges,
            bool(left_raw and left_raw[-1].isalnum()),
            bool(right_raw and right_raw[0].isalnum()),
            bool(re.match(r"\s*[?]", right_raw)),
            bool(re.match(r"\s*[.,!;]", right_raw)),
            bool(re.match(r"\s*$", right_raw)),
            bool(re.match(r"^\s*$", left_raw)),
            len(WORD_TOKEN.findall(left)),
            len(WORD_TOKEN.findall(right)),
            len(WORD_TOKEN.findall(GREETING_WORDS.sub("", left + " " + right))),
            sum(x.isdigit() for x in left_window),
            sum(x.isdigit() for x in right_window),
            len(buyer_candidates),
            len(buyer_groups),
            anchor_order[message_idx, anchor],
            len(buyer_groups) - anchor_order[message_idx, anchor] - 1,
            len(message_spans[message_idx]),
            len(
                {
                    variant_anchor
                    for variant_start, variant_end, variant_anchor, variant_kind in message_spans[
                        message_idx
                    ]
                }
            ),
            anchor_counts[message_idx, anchor],
            fragment_counts[fragment.lower()],
            number_repetitions[number_value],
            end
            == max(
                variant_end
                for variant_start, variant_end, variant_kind, candidate_value in variants
            ),
            start
            == min(
                variant_start
                for variant_start, variant_end, variant_kind, candidate_value in variants
            ),
            sum(
                variant_end > end
                for variant_start, variant_end, variant_kind, candidate_value in variants
                if variant_start == start
            ),
            log_amount(max(candidate_value[0] for candidate_value in same_start_values))
            - log_amount(amount),
            log_amount(
                max((candidate_value[0] for candidate_value in other_values), default=0)
            )
            - log_amount(amount),
            log_amount(
                max((candidate_value[2] for candidate_value in other_values), default=0)
            )
            - log_amount(number_value),
            sum(
                any(
                    candidate_value[0] > amount and candidate_value[0] > 0
                    for _, _, _, candidate_value in variants
                )
                for key, variants in variants_by_anchor.items()
                if key != (message_idx, anchor)
            ),
            prev_seller_idx >= 0,
            next_seller_idx >= 0,
            message_idx - prev_seller_idx if earlier_sellers else -1,
            next_seller_idx - message_idx if later_sellers else -1,
            len(prev_seller),
            len(next_seller),
            len(prev_buyer),
            len(next_buyer),
            prev_seller_idx == message_idx - 1,
            next_seller_idx == message_idx + 1,
            "<VOICE>" in raw,
            "подробности" in raw.lower(),
            len(WORD_TOKEN.findall(prev_seller)),
            len(WORD_TOKEN.findall(next_seller)),
        ]
        for other in (prev_seller_idx, next_seller_idx, prev_buyer_idx, next_buyer_idx):
            turn_amounts = message_amounts[other] if other >= 0 else []
            amount_gaps = [
                log_amount(candidate_value[0]) - log_amount(amount)
                for candidate_value in turn_amounts
            ]
            numeric.extend(
                (
                    len(turn_amounts),
                    min((abs(z) for z in amount_gaps), default=-1),
                    min(amount_gaps, default=-99),
                    max(amount_gaps, default=-99),
                    any(
                        candidate_value[0] == amount and amount > 0
                        for candidate_value in turn_amounts
                    ),
                    any(
                        candidate_value[2] == number_value and number_value > 0
                        for candidate_value in turn_amounts
                    ),
                    log_amount(
                        max(
                            (candidate_value[2] for candidate_value in turn_amounts),
                            default=0,
                        )
                    )
                    - log_amount(number_value),
                )
            )
        for s in (
            left[-125:],
            right[:125],
            prev_seller,
            next_seller,
            prev_buyer,
            next_buyer,
        ):
            numeric.extend(bool(pat.search(s)) for pat in PATTERNS)
        suffix_near = normalize(right_raw[:24])
        leftword = WORD_TOKEN.findall(left[-50:])
        rightword = WORD_TOKEN.findall(right[:50])
        categories = [
            vertical,
            digit_shape,
            short_digit_shape,
            suffix,
            head[0].lower() if head else "",
            leftword[-1] if leftword else "",
            rightword[0] if rightword else "",
            left[-1:] or "_",
            right[:1] or "_",
            fragment[-1] if not fragment[-1].isdigit() else "#",
            str(int(number_value))[-2:] if number_value < 1e15 else "_",
        ]
        marked_shape = " __shape_" + normalize(fragment) + " "
        text_local = left[-180:] + " __price__ " + right[:180]
        text_shape = left[-100:] + marked_shape + right[:115]
        text_reply = f" {prev_seller} __buyer__ {left[-100:]} __price__ {right[:150]} __seller__ {next_seller} "
        text_adj = f" {prev_seller} {prior_seller} __next__ {next_seller} {following_seller} __buyeradj__ {prev_buyer} __next__ {next_buyer} "
        texts = [
            text_local,
            text_shape,
            text_reply,
            text_adj,
            combined,
            left[-26:] + " | " + digit_shape + " | " + right[:27],
            vertical.lower() + " " + local_clause,
            f"{digit_shape} | {left[-12:]} | {suffix_near}",
        ]
        yield (message_idx, anchor, start, end, fragment), numeric, categories, texts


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


def encode_candidates(data, model_name=MODEL_NAME, threads=2):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = (
        AutoModel.from_pretrained(model_name, add_pooling_layer=False).to(device).eval()
    )
    local_contexts, seller_contexts = data.contexts[0], data.contexts[2]
    vertical_prefix = {
        "Goods": "товар",
        "Transport": "транспорт",
        "Realty": "недвижимость",
        "Services": "услуги",
    }
    vert_ids = {
        key: tokenizer.encode(value, add_special_tokens=False)
        for key, value in vertical_prefix.items()
    }
    texts = []
    for i, marked in enumerate(local_contexts):
        before, _, after = marked.partition("__price__")
        prev_seller, _, rest = seller_contexts[i].partition("__buyer__")
        _, _, next_seller = rest.rpartition("__seller__")
        shape = "".join(
            "#" if char.isdigit() else char for char in data.spans[i][-1].lower()
        )
        texts.append(
            (before[-100:], after[:100], prev_seller[:66], next_seller[:66], shape)
        )
    columns = list(zip(*texts))
    ids = []
    for column in columns:
        ids.append(
            tokenizer(list(column), add_special_tokens=False, verbose=False).input_ids
        )
    seq_to_index = {}
    sequences = []
    positions = []
    inverse = []
    cls, sep, mask = (
        tokenizer.cls_token_id,
        tokenizer.sep_token_id,
        tokenizer.mask_token_id,
    )
    for i, (before, after, prev, nxt, shape) in enumerate(zip(*ids)):
        prefix = (
            [cls] + vert_ids[data.categories[i, 0]] + prev[:7] + [sep] + before[-13:]
        )
        seq = tuple(prefix + [mask] + shape[:7] + after[:13] + [sep] + nxt[:8] + [sep])
        index = seq_to_index.get(seq)
        if index is None:
            index = len(sequences)
            seq_to_index[seq] = index
            sequences.append(seq)
            positions.append(len(prefix))
        inverse.append(index)

    width = encoder.config.hidden_size
    vectors = np.zeros((len(sequences), 2 * width), dtype=np.float32)
    order = np.argsort([len(seq) for seq in sequences], kind="stable")
    batch_size = 192 if device.type == "cuda" else 96
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            ix = order[start : start + batch_size]
            inputs = tokenizer.pad(
                {"input_ids": [list(sequences[i]) for i in ix]},
                padding=True,
                return_tensors="pt",
            ).to(device)
            hidden = encoder(**inputs).last_hidden_state
            mask_hidden = hidden[
                torch.arange(len(ix), device=device),
                torch.tensor([positions[i] for i in ix], device=device),
            ]
            cls_hidden = hidden[:, 0]
            vectors[ix] = torch.cat((mask_hidden, cls_hidden), dim=1).cpu().numpy()
            if start and start % (batch_size * 80) == 0:
                print(f"RuBERT: {start:,} / {len(order):,}", flush=True)
    return vectors[np.asarray(inverse)]


def head_predictions(vectors, features, labels, train_mask, threads=2, seed=201):
    import torch
    from torch import nn

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    columns = np.column_stack((vectors, features))
    scaler = StandardScaler()
    scaler.fit(columns[train_mask])
    arr = scaler.transform(columns).clip(-8, 8).astype(np.float32)
    content = torch.as_tensor(arr, device=device)
    target = torch.as_tensor(labels.astype(np.float32), device=device)
    train = np.flatnonzero(train_mask)

    model = nn.Sequential(
        nn.Dropout(0.10),
        nn.Linear(arr.shape[1], 192),
        nn.LayerNorm(192),
        nn.GELU(),
        nn.Dropout(0.30),
        nn.Linear(192, 64),
        nn.GELU(),
        nn.Dropout(0.20),
        nn.Linear(64, 1),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0012, weight_decay=0.025)
    criterion = nn.BCEWithLogitsLoss()
    predictions = []
    for epoch in range(12):
        model.train()
        for ids in np.array_split(
            rng.permutation(train), int(np.ceil(len(train) / 256))
        ):
            optimizer.zero_grad(set_to_none=True)
            logits = model(content[ids]).squeeze(1)
            loss = criterion(logits, target[ids])
            loss.backward()
            optimizer.step()
        if epoch in (5, 8, 11):
            model.eval()
            with torch.inference_mode():
                scores = torch.cat(
                    [model(x).squeeze(1).sigmoid() for x in content.split(1024)]
                )
                predictions.append(scores.cpu().numpy())
    return np.mean(predictions, axis=0)


def nearest_price_scores(data, vectors, training_rows, prediction_rows):
    with threadpool_limits(limits=1):
        pca = PCA(n_components=128, svd_solver="randomized", random_state=427)
        pca.fit(vectors[training_rows])
        embeddings = normalize_embeddings(pca.transform(vectors))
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


BUDGET_QUESTION = re.compile(
    r"\b(?:како(?:й|го|му)|на каку(?:ю|ю сумму)|сколько|в как(?:ой|ую))\s+"
    r"(?:\w+\s+){0,4}(?:бюджет\w*|сумм\w*|рассчитыва\w*|готов\w*\s+(?:заплатить|потратить))|"
    r"\bбюджет\s+како(?:й|го)|\bсколько\s+готов\w*\s+(?:дать|заплатить|потратить)",
    re.IGNORECASE,
)
NO_ANSWER = re.compile(
    r"\b(?:не знаю|не определил\w*|затрудняюсь|а у вас|сколько у вас|скажет\w*)\b",
    re.IGNORECASE,
)
BUDGET_REPLY_START = re.compile(
    r"^\s*(?:(?:ну|думаю|до|около|где-то|примерно|для начала|максимум|пока|за)\s+){0,5}$",
    re.IGNORECASE,
)


def budget_reply_scores(data, scores, split, filepath):
    with filepath.open(encoding="utf-8", newline="") as f:
        rows = {
            r["chat_id"]: json.loads(r["payload"])
            for r in csv.DictReader(f)
            if r["vertical"] == "Services"
        }
    result = np.zeros(len(data.spans), dtype=bool)
    for k in np.flatnonzero(
        data.rows_for(split) & (data.categories[:, 0] == "Services")
    ):
        message, _, start, _, _ = data.spans[k]
        turns = rows[data.chats[data.chat_index[k]][1]]
        if (
            message == 0
            or not turns[message - 1]["side"]
            or not BUDGET_QUESTION.search(turns[message - 1]["text"])
        ):
            continue
        reply = turns[message]["text"]
        if NO_ANSWER.search(reply) or not BUDGET_REPLY_START.fullmatch(reply[:start]):
            continue
        result[k] = True
    adjusted = scores.copy()
    adjusted[result] += 0.20 * (1 - adjusted[result])
    return adjusted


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


def predict_scores(data, training_rows, validation_rows, vectors, threads, quality):
    text, amount_index = text_scores(data, training_rows)
    features = add_text_features(data.numeric, text, data.chat_index, amount_index)
    classic = fit_classic(data, features, training_rows, validation_rows, threads)
    if vectors is None:
        return classic

    neural = np.mean(
        [
            head_predictions(
                vectors, features, data.matches_target, training_rows, threads, seed
            )
            for seed in (261, 433)
        ],
        axis=0,
    )
    scores = (classic + neural) / 2
    if quality:
        prediction_rows = (
            validation_rows if validation_rows is not None else data.rows_for("test")
        )
        scores = quality_scores(data, scores, vectors, training_rows, prediction_rows)
    return scores


def main():
    parser = argparse.ArgumentParser(
        description="Собрать answer.csv для задания Авито."
    )
    parser.add_argument(
        "data_dir", type=Path, help="Папка с train.csv, val.csv и test.csv"
    )
    parser.add_argument("--neural", action="store_true", help="Добавить RuBERT")
    parser.add_argument(
        "--quality", action="store_true", help="Запустить итоговый ансамбль"
    )
    parser.add_argument(
        "--budget-reply", action="store_true", help="Учесть ответы на вопрос о бюджете"
    )
    parser.add_argument("--encoder", default=MODEL_NAME)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if args.budget_reply and not args.quality:
        parser.error("--budget-reply используется вместе с --quality")

    paths = {
        split: args.data_dir / f"{split}.csv" for split in ("train", "val", "test")
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    data = load_candidates(paths)
    vectors = None
    if args.neural or args.quality:
        vectors = encode_candidates(data, args.encoder, args.threads)

    validation_scores = predict_scores(
        data,
        data.rows_for("train"),
        data.rows_for("val"),
        vectors,
        args.threads,
        args.quality,
    )
    if args.budget_reply:
        validation_scores = budget_reply_scores(
            data, validation_scores, "val", paths["val"]
        )
    validation = dialogue_predictions(data, validation_scores, "val")
    thresholds = tune_thresholds(validation)
    report = evaluate(validation, thresholds)
    print(report.to_string(index=False))
    print(f"Макро-F1 на val.csv: {report['F1'].mean():.5f}")

    test_scores = predict_scores(
        data, data.rows_for("train", "val"), None, vectors, args.threads, args.quality
    )
    if args.budget_reply:
        test_scores = budget_reply_scores(data, test_scores, "test", paths["test"])
    test = dialogue_predictions(data, test_scores, "test")
    write_submission(test, thresholds, paths["test"], args.data_dir / "answer.csv")


if __name__ == "__main__":
    main()
