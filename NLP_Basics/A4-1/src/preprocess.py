"""1단계: NSMC 리뷰를 불러와 정제하고 토큰화한다.

실행: python src/preprocess.py
입력: data/ratings_train.txt
출력: data/reviews.csv (doc_id, document, label, tokens)
"""
import re
from pathlib import Path

import pandas as pd
from konlpy.tag import Okt

DATA_DIR = Path(__file__).parent.parent / "data"
RAW_PATH = DATA_DIR / "ratings_train.txt"
OUT_PATH = DATA_DIR / "reviews.csv"

PER_LABEL = 2500     # 긍정/부정 각각 뽑을 개수
RANDOM_STATE = 42

# 남길 품사. 조사, 어미, 문장부호는 의미가 약해서 버린다.
# VerbPrefix는 "안", "못" 같은 부정어라 감정 분류에 필요해서 남긴다.
# Alpha는 "ost", "cg" 같은 영어 단어다.
KEEP_POS = {"Noun", "Verb", "Adjective", "Adverb", "VerbPrefix", "Alpha"}

# 긍정/부정 어느 쪽에나 흔해서 구분에 도움이 안 되는 단어
STOPWORDS = {
    "영화", "것", "거", "수", "때", "점", "이", "그", "저", "나", "내",
    "하다", "되다", "이다", "보다",
}

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"01[016789][-.\s]?\d{3,4}[-.\s]?\d{4}")


def load_reviews(path=RAW_PATH):
    """결측치, 중복, 연락처가 든 리뷰를 빼고 라벨별로 같은 수를 뽑는다."""
    df = pd.read_csv(path, sep="\t")
    df = df.dropna(subset=["document"]).drop_duplicates(subset=["document"])

    has_contact = df["document"].str.contains(EMAIL) | df["document"].str.contains(PHONE)
    df = df[~has_contact]

    pos = df[df["label"] == 1].sample(PER_LABEL, random_state=RANDOM_STATE)
    neg = df[df["label"] == 0].sample(PER_LABEL, random_state=RANDOM_STATE)
    return pd.concat([pos, neg])[["document", "label"]].reset_index(drop=True)


def clean_text(text):
    """소문자로 바꾸고 한글 음절, 영문, 숫자, 공백만 남긴다.

    숫자는 형태소 분석이 단어를 잘 나누도록 두고, 뒤의 품사 필터에서 버린다.
    """
    text = text.lower()
    text = re.sub(r"[^가-힣a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_okt = None


def tokenize(text):
    """정제 -> 형태소 분석 -> 품사 필터 -> 불용어 제거"""
    global _okt
    if _okt is None:
        _okt = Okt()

    text = clean_text(text)
    if not text:
        return []
    tagged = _okt.pos(text, stem=True)   # stem=True: "재밌었다" -> "재밌다"
    return [word for word, pos in tagged if pos in KEEP_POS and word not in STOPWORDS]


def main():
    df = load_reviews()
    tokens = df["document"].map(tokenize)

    # 토큰이 하나도 안 남은 리뷰는 벡터가 0이 되므로 제외한다.
    keep = tokens.map(len) > 0
    dropped = int((~keep).sum())
    df = df[keep].reset_index(drop=True)
    tokens = tokens[keep].reset_index(drop=True)

    df.insert(0, "doc_id", range(len(df)))
    df["tokens"] = tokens.map(" ".join)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8")

    vocab = {word for doc in tokens for word in doc}
    print("=== 전처리 결과 ===")
    print(f"문서 수: {len(df)} (토큰이 없어 제외: {dropped})")
    print(f"긍정: {(df['label'] == 1).sum()} / 부정: {(df['label'] == 0).sum()}")
    print(f"단어 종류: {len(vocab)}")
    print(f"문서당 평균 토큰: {tokens.map(len).mean():.1f}")
    print(f"저장: {OUT_PATH.name}\n")
    for _, row in df.head(3).iterrows():
        print(f"원문: {row['document']}\n토큰: {row['tokens'].split()}\n")


if __name__ == "__main__":
    main()
