"""3단계: 코사인 유사도 기반 리뷰 검색

실행: python src/main.py --query "배우 연기가 최고" --topk 5
"""
import argparse

import numpy as np

from preprocess import tokenize
from tfidf import TfidfNumpy, load_documents


def cosine_similarity(matrix, vector):
    """행렬의 각 행과 벡터 사이의 코사인 유사도 = 내적 / (길이 * 길이)"""
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
    norms[norms == 0] = 1
    return matrix @ vector / norms


class SearchEngine:
    def __init__(self):
        self.df = load_documents()
        docs = self.df["tokens"].tolist()
        self.model = TfidfNumpy().fit(docs)
        self.matrix = self.model.transform(docs)

    def search(self, query, topk=5):
        """[(점수, 문서 ID, 스니펫), ...]을 점수가 높은 순으로 반환한다."""
        query_vector = self.model.transform([tokenize(query)])[0]
        scores = cosine_similarity(self.matrix, query_vector)

        results = []
        for i in np.argsort(-scores, kind="stable")[:topk]:
            if scores[i] == 0:          # 겹치는 단어가 없으면 결과로 치지 않는다
                break
            row = self.df.iloc[i]
            results.append((float(scores[i]), int(row["doc_id"]), row["document"][:60]))
        return results


def main():
    parser = argparse.ArgumentParser(description="TF-IDF 리뷰 검색기")
    parser.add_argument("--query", required=True, help="검색어")
    parser.add_argument("--topk", type=int, default=5, help="결과 개수")
    args = parser.parse_args()

    results = SearchEngine().search(args.query, args.topk)

    print("=== 검색 결과 ===")
    print(f'Query: "{args.query}" -> 토큰: {tokenize(args.query)}\n')
    if not results:
        print("일치하는 단어가 있는 문서가 없습니다.")
    for rank, (score, doc_id, snippet) in enumerate(results, 1):
        print(f"{rank}. [{score:.3f}] (문서 {doc_id}) {snippet}")


if __name__ == "__main__":
    main()
