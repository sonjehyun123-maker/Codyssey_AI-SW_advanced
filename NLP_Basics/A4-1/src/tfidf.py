"""2단계: TF-IDF를 NumPy로 직접 구현하고 sklearn 결과와 비교한다.

실행: python src/tfidf.py   (먼저 python src/preprocess.py 를 실행해야 한다)
"""
from pathlib import Path

import numpy as np
import pandas as pd

REVIEWS_PATH = Path(__file__).parent.parent / "data" / "reviews.csv"


def load_documents():
    """전처리된 리뷰를 읽고 tokens 열을 단어 리스트로 되돌린다."""
    df = pd.read_csv(REVIEWS_PATH)
    df["tokens"] = df["tokens"].str.split()
    return df


class TfidfNumpy:
    """tf-idf(t, d) = tf(t, d) * (ln((1 + N) / (1 + df(t))) + 1), 이후 행별 L2 정규화"""

    def fit(self, docs):
        """단어 사전을 만들고 IDF를 계산한다."""
        words = sorted({word for doc in docs for word in doc})
        self.vocab = {word: i for i, word in enumerate(words)}

        tf = self.count(docs)
        n_docs = tf.shape[0]
        doc_freq = (tf > 0).sum(axis=0)                     # 단어가 나온 문서 수
        self.idf = np.log((1 + n_docs) / (1 + doc_freq)) + 1
        return self

    def count(self, docs):
        """TF 행렬: 행 = 문서, 열 = 단어, 값 = 등장 횟수"""
        tf = np.zeros((len(docs), len(self.vocab)))
        for row, doc in enumerate(docs):
            for word in doc:
                col = self.vocab.get(word)
                if col is not None:                         # 사전에 없는 단어는 무시
                    tf[row, col] += 1
        return tf

    def transform(self, docs):
        """TF * IDF를 계산하고 각 행의 길이를 1로 맞춘다."""
        tfidf = self.count(docs) * self.idf
        norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
        norms[norms == 0] = 1                               # 0으로 나누기 방지
        return tfidf / norms


def verify():
    """같은 토큰을 sklearn에 넣어 오차를 확인한다. (sklearn은 검증용)"""
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = load_documents()["tokens"].tolist()
    model = TfidfNumpy().fit(docs)
    mine = model.transform(docs)

    sk = TfidfVectorizer(
        analyzer=lambda doc: doc,       # 이미 토큰화된 리스트를 그대로 사용
        smooth_idf=True, sublinear_tf=False, norm="l2",
    )
    theirs = sk.fit_transform(docs).toarray()

    same_vocab = list(model.vocab) == list(sk.get_feature_names_out())
    error = np.abs(mine - theirs)
    passed = same_vocab and error.max() < 1e-6

    print("=== TF-IDF 구현 검증 결과 ===")
    print(f"TF-IDF 행렬 shape: {mine.shape}")
    print("sklearn 설정: smooth_idf=True, sublinear_tf=False, norm='l2'")
    print(f"단어 사전 일치: {same_vocab}")
    print(f"최대 오차: {error.max():.2e}")
    print(f"평균 오차: {error.mean():.2e}")
    print(f"결과: {'PASS' if passed else 'FAIL'} (허용 오차 1e-6)")


if __name__ == "__main__":
    verify()
