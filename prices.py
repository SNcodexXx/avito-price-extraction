"""Find alternative price boundaries while retaining the original text offsets."""

import math
import re

HORIZONTAL_SPACE = r"[ \t\u00a0\u202f]"
# Prefer complete groups, while retaining alternate interpretations of ambiguous separators.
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
        # A spaced group of digits sometimes represents separate amounts.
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
