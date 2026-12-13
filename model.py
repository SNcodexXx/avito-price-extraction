"""Extract exact price fragments and describe their context."""

import csv
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from prices import (
    NUMBER_PATTERN,
    RANGE_SEPARATOR,
    extract_spans,
    log_amount,
    normalize,
    price_value,
)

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
    # Leave buyer text intact for output. Normalized copies are used only for the models.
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
        # Summarize nearby turns, retaining offer, rejection, and counteroffer cues.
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
            # Conversation and candidate position.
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
            # Formatting and numeric value.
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
            # Competing amounts and alternative boundaries.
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
            # Nearby buyer and seller turns.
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
        # Compare the amount with the numbers in the four nearby turns.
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
