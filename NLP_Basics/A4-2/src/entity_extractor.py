"""Regex 5-Pattern Entity Extractor (Email, Phone, Date, Price, URL)"""
import re
from collections import namedtuple
from datetime import date

# kind: 종류, raw: 원문, value: 정규화한 값, start/end: 원문에서의 위치
Entity = namedtuple("Entity", "kind raw value start end")

PATTERNS = {
    # http(s):// 또는 www.로 시작하고, 공백이나 따옴표, 꺾쇠, 한글이 나오면 끝난다.
    "url": re.compile(r"""
        (?:https?://|(?<![A-Za-z0-9.@])www\.)
        [^\s<>"'가-힣]+
    """, re.VERBOSE | re.IGNORECASE),

    # 아이디 @ 도메인 . 최상위 도메인. sub.domain.co.kr처럼 점이 여러 개여도 된다.
    "email": re.compile(r"""
        (?<![A-Za-z0-9._%+-])
        [A-Za-z0-9._%+-]+
        @
        (?:[A-Za-z0-9-]+\.)+
        [A-Za-z]{2,}
    """, re.VERBOSE),

    # (?P=sep)는 앞에서 쓴 구분자를 뒤에서도 똑같이 쓰는지 확인한다.
    "date": re.compile(r"""
        (?<![\d.-])
        (?:
            (?P<y1>\d{4})\s?년\s?(?P<m1>\d{1,2})\s?월\s?(?P<d1>\d{1,2})\s?일
          | (?P<y2>\d{4})(?P<sep>[-/.])\s?(?P<m2>\d{1,2})(?P=sep)\s?(?P<d2>\d{1,2})(?![\d-])
        )
    """, re.VERBOSE),

    # 휴대폰, 지역번호, 070, 대표번호(1588 등). 구분자는 -, ., 공백 또는 없음.
    "phone": re.compile(r"""
        (?<![\d-])
        (?:
            (?:\+82[-.\s]?\(?0?|\(?0)
            (?P<area>1[016789]|2|[3-6][1-5]|70)
            \)?[-.\s]?
            (?P<mid>\d{3,4})[-.\s]?(?P<last>\d{4})
          | (?P<rep>1[568]\d{2})-(?P<rep_last>\d{4})
        )
        (?![\d-])
    """, re.VERBOSE),

    # $100, ₩50,000 / 1,200달러 / 10,000원, 3만 5천원, 1억 2,500만원
    "amount": re.compile(r"""
        (?P<sign>[$₩￦])\s?(?P<n1>\d[\d,]*(?:\.\d+)?)(?:\s?원)?
      | (?<![\d.,])(?P<n2>\d[\d,]*(?:\.\d+)?)\s?달러
      | (?<![\d.,])
        (?P<won>\d[\d,]*(?:\.\d+)?
            (?:\s?[십백천만억조]+(?:\s?\d[\d,]*)?)*)
        \s?원(?!칙)
    """, re.VERBOSE),
}

SMALL_UNITS = {"십": 10, "백": 100, "천": 1000}
BIG_UNITS = {"만": 10**4, "억": 10**8, "조": 10**12}


def to_number(text):
    """콤마를 빼고 숫자로 바꾼다. 소수점 아래가 없으면 정수로 돌려준다."""
    number = float(text.replace(",", ""))
    return int(number) if number.is_integer() else number


def korean_amount(text):
    """'1억 2천만'을 120000000으로 바꾼다. 만/억/조를 만나면 앞에 모은 값에 곱한다."""
    total, section, number = 0, 0, None
    for token in re.findall(r"\d[\d,]*(?:\.\d+)?|[십백천만억조]", text):
        if token in SMALL_UNITS:
            section += (1 if number is None else number) * SMALL_UNITS[token]
            number = None
        elif token in BIG_UNITS:
            section += number or 0
            total += (section or 1) * BIG_UNITS[token]
            section, number = 0, None
        else:
            number = to_number(token)
    return round(total + section + (number or 0))


def normalize_url(match):
    """문장부호와 짝이 없는 닫는 괄호를 떼고, 프로토콜과 호스트를 소문자로 바꾼다."""
    raw = match.group()
    while raw and (raw[-1] in ".,!?;:" or (raw[-1] == ")" and raw.count(")") > raw.count("("))):
        raw = raw[:-1]

    url = raw if "://" in raw else "https://" + raw
    scheme, rest = url.split("://", 1)
    host = re.match(r"[^/?#]*", rest).group()
    if not host:
        return None
    return raw, f"{scheme.lower()}://{host.lower()}{rest[len(host):]}"


def normalize_email(match):
    return match.group(), match.group().lower()


def normalize_date(match):
    """ISO 8601(YYYY-MM-DD)로 바꾼다. 2월 31일처럼 없는 날짜는 버린다."""
    g = match.groupdict()
    try:
        value = date(int(g["y1"] or g["y2"]), int(g["m1"] or g["m2"]), int(g["d1"] or g["d2"]))
    except ValueError:
        return None
    return match.group(), value.isoformat()


def normalize_phone(match):
    """010-1234-5678처럼 하이픈으로 통일한다."""
    g = match.groupdict()
    if g["rep"]:
        return match.group(), f"{g['rep']}-{g['rep_last']}"
    return match.group(), f"0{g['area']}-{g['mid']}-{g['last']}"


def normalize_amount(match):
    """통화와 관계없이 숫자로 바꾼다. 원화는 항상 정수다."""
    g = match.groupdict()
    if g["won"]:
        return match.group(), korean_amount(g["won"])
    return match.group(), to_number(g["n1"] or g["n2"])


NORMALIZERS = {
    "url": normalize_url,
    "email": normalize_email,
    "date": normalize_date,
    "phone": normalize_phone,
    "amount": normalize_amount,
}


class EntityExtractor:
    def extract(self, text):
        """PATTERNS 순서대로 찾고, 앞에서 찾은 구간과 겹치면 버린다. 결과는 원문 순서다."""
        entities = []
        for kind, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                normalized = NORMALIZERS[kind](match)
                if normalized is None:
                    continue
                raw, value = normalized
                start, end = match.start(), match.start() + len(raw)
                if any(start < e.end and e.start < end for e in entities):
                    continue
                entities.append(Entity(kind, raw, value, start, end))
        return sorted(entities, key=lambda e: e.start)


if __name__ == "__main__":
    sample = "2024년 5월 1일에 산 3만 5천원 제품, cs@mall.com이나 010.1234.5678로 연락 주세요"
    for entity in EntityExtractor().extract(sample):
        print(entity)
